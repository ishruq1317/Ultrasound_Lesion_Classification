"""Build the published model files (the 'release build') from the frozen thesis outputs, and score it on the external test set.

    python evaluation/build_release.py --pipeline <thesis pipeline folder> --out <model folder>

Why a release build: the thesis's final system F averages every member over three training seeds, but checkpoints were saved
for seed 42 only, and member A (FM-Adapt LP-FT) has no saved checkpoint. Nothing is retrained here. The release build is
  members B, C, D (crop) + G (whole image), seed-42 checkpoints of the 'all5' runs, unchanged (converted to safetensors)
  stacker: the thesis recipe (local_analysis/system_lib.fit_stacker) on members B, C, D, fitted on validation rows only
  threshold: Youden point of the stacker on the same validation rows (as in lockbox_eval.val_scores)
Its external AUROC is computed from the seed-42 lock-box predictions saved by the thesis runs, with the thesis's primary-set rule
(one image per byte-identical group, conflicting groups excluded). Labels come from lockbox_labels/lockbox_labels.csv; the sealed key
file is not opened. The same code also recomputes the thesis's frozen system F as a check (must give AUROC 0.910).
This evaluation was added after unblinding and is not part of the pre-registered analysis.
"""
import argparse, hashlib, json, os, sys
import numpy as np, pandas as pd, torch
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score, roc_curve

ap = argparse.ArgumentParser()
ap.add_argument('--pipeline', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
P = os.path.abspath(a.pipeline); OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(P, 'local_analysis'))
import system_lib as S                                   # noqa: E402  (thesis code, unchanged)
from geometry_auto import load as load_geo               # noqa: E402
from stats_utils import delong_ci                        # noqa: E402

CK = os.path.join(P, 'results', 'breast', 'b14', 'out')
FILES = {'B': ('dinov3_vitl16', 'sq', 'ckpt_BR_all5_FT_dinov3_vitl16_sq_s42.pt'),
         'C': ('convnext_tiny', 'sq', 'ckpt_BR_all5_FT_convnext_tiny_sq_s42.pt'),
         'D': ('densenet121', 'sq', 'ckpt_BR_all5_FT_densenet121_sq_s42.pt'),
         'G': ('convnext_tiny', 'whole', 'ckpt_BR_all5_FT_convnext_tiny_whole_s42.pt')}
SEG = os.path.join(P, 'results', 'breast', 'b13', 'out', 'ckpt_seg_all5.pt')
CROP, N_DEV = ['B', 'C', 'D'], 4521
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def convert(src, dst):
    sd = {k: v.contiguous() for k, v in torch.load(src, map_location='cpu').items()}
    save_file(sd, os.path.join(OUT, dst), metadata={'source': os.path.basename(src), 'source_sha256': sha(src)})
    return dict(file=dst, source=os.path.basename(src), source_sha256=sha(src))


# 1. weights (fp16, exactly as saved by the thesis runs)
members = {}
for k, (bb, inp, f) in FILES.items():
    members[k] = dict(backbone=bb, input=inp, **convert(os.path.join(CK, f), f'member_{k}_{bb}_{inp}.safetensors'))
seg = convert(SEG, 'lesion_finder_unet_convnext_tiny.safetensors')

# 2. stacker and threshold, thesis recipe on members B, C, D (validation rows only)
geo_dev, geo_lb = load_geo()
st, shared = S.fit_stacker('all5', CROP, geo_dev)
V = {m: S.val_rows('all5', m) for m in CROP + ['G']}
vy, vp = [], []
for s in shared:
    idx, y = V['G'][s][0], V['G'][s][1]
    X = np.c_[np.mean([V[m][s][2] for m in CROP], 0), V['G'][s][2], geo_dev.loc[idx, S.GEO].to_numpy()]
    vp.append(st.predict_proba(np.where(np.isnan(X), st.nan_fill_, X))[:, 1]); vy.append(y)
f_, t_, th = roc_curve(np.concatenate(vy), np.concatenate(vp)); thr = float(th[int(np.argmax(t_ - f_))])
sc, lr = st[0], st[-1]
stacker = dict(features=['mean_logit_crop_members', 'logit_whole_member', *S.GEO], mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
               coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]), nan_fill=st.nan_fill_.tolist(), fitted_on_seeds=shared)


def stack(X):
    return st.predict_proba(np.where(np.isnan(X), st.nan_fill_, X))[:, 1]


# 3. external test (GDPH&SYSUCC), from saved predictions
lb_ids = np.load(os.path.join(P, 'lockbox_crops', 'lockbox_crops.npz'))['lb_id'].astype(str)
z = {m: np.load(os.path.join(CK, f'preds_{FILES[m][2][5:-3]}.npz')) for m in FILES}
idx = z['B']['lockbox_idx']; assert all(np.array_equal(z[m]['lockbox_idx'], idx) for m in z)
ids = lb_ids[idx - N_DEV]
lg = {m: z[m]['lockbox_logits_tta'][:, 0].astype(float) for m in z}
Xr = np.c_[np.mean([lg[m] for m in CROP], 0), lg['G'], geo_lb.loc[ids, S.GEO].to_numpy()]
scores = {'release_build': stack(Xr)}
frozen = pd.read_csv(os.path.join(P, 'results', 'breast', 'lockbox', 'PREDICTIONS_FROZEN.csv')).set_index('lb_id')
scores['thesis_F_check'] = frozen.loc[ids, 'prob_F'].to_numpy()
lab = pd.read_csv(os.path.join(P, 'lockbox_labels', 'lockbox_labels.csv')).set_index('lb_id')
man = pd.read_csv(os.path.join(P, 'lockbox_bundle', 'manifest_blind.csv')).set_index('lb_id')
d = pd.DataFrame({'label': lab.loc[ids, 'label'].to_numpy(), 'exact_group': man.loc[ids, 'exact_group'].to_numpy(),
                  'group': man.loc[ids, 'group'].to_numpy(), **scores}, index=ids)
conflict = d.groupby('exact_group').label.transform('nunique') > 1
prim = d[~conflict].drop_duplicates('exact_group', keep='first')
y, groups = prim.label.to_numpy().astype(int), prim.group.to_numpy()
rng = np.random.RandomState(0); ug = np.unique(groups); rows = {g: np.where(groups == g)[0] for g in ug}
boot = {k: [] for k in scores}
for _ in range(2000):
    i = np.concatenate([rows[g] for g in rng.choice(ug, len(ug))])
    for k in scores:
        boot[k].append(roc_auc_score(y[i], prim[k].to_numpy()[i]))
ext = dict(n=len(prim), malignant=int(y.sum()), benign=int((y == 0).sum()))
for k in scores:
    p = prim[k].to_numpy(); auc, lo, hi = delong_ci(y, p)
    ext[k] = dict(auroc=round(auc, 4), delong_ci=[round(lo, 5), round(hi, 5)], cluster_boot_ci=np.round(np.percentile(boot[k], [2.5, 97.5]), 5).tolist())
h = (prim['release_build'].to_numpy() >= thr).astype(int)
ext['release_build'].update(threshold=round(thr, 4), accuracy=round(float((h == y).mean()), 4),
                            sensitivity=round(float(h[y == 1].mean()), 4), specificity=round(float(1 - h[y == 0].mean()), 4))
assert abs(ext['thesis_F_check']['auroc'] - 0.910) < 0.0006, ext['thesis_F_check']   # the evaluation code reproduces the thesis

cfg = dict(name='LCG-Stack release build (seed 42)', version='1.0.0', image_size=256, crop_members=CROP, whole_member='G',
           cam_member='C', members=members, lesion_finder=seg, stacker=stacker, threshold=thr,
           note='Seed-42 members B, C, D, G of the thesis system F, with the thesis stacker recipe refitted on B, C, D. '
                'The thesis F averaged three seeds and also included member A, whose weights were not saved.')
json.dump(cfg, open(os.path.join(OUT, 'config.json'), 'w'), indent=1)
json.dump(dict(external_test_GDPH_SYSUCC_primary=ext, note='Computed after unblinding from the saved seed-42 predictions; not part of the pre-registered analysis.'),open(os.path.join(OUT, 'release_eval.json'), 'w'), indent=1)
print(json.dumps(ext, indent=1))
