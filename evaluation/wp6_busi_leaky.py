"""PLAN_WIN WP6 item 3: BUSI leakage inflation. ConvNeXt-T fine-tuned from ImageNet (same recipe) under two 5-fold protocols:
  leaky   image-level StratifiedKFold (near-duplicates can sit in train and test: the protocol of the 0.97+ BUSI papers)
  grouped StratifiedGroupKFold over near-duplicate groups (our protocol)
on the whole image (member G's input) and on the square crop (member C's input). Per input and protocol: pooled out-of-fold AUROC
with a cluster-bootstrap CI over near-duplicate groups, per-fold mean +- SD, accuracy at the max-accuracy threshold chosen on each
fold's validation rows; and the paired leaky - grouped AUROC difference (bootstrap over groups; every image has one prediction per
protocol). Labelled LEAKY: the leaky number is comparable only with image-level papers, never a claim of real performance.
Writes results/breast/tables/wp6_busi_leaky.csv.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import system_lib as S
from indomain_eval import thresholds

PROTO = {'leaky': 'busileaky_f{}', 'grouped': 'indom_busi_k5_f{}'}
MEM = {'whole': 'G', 'sq': 'C'}


def pooled(proto, m):
    I, Y, P, A, Fo = [], [], [], [], []
    for i in range(5):
        sp = PROTO[proto].format(i); te = S.member(sp, m, 'test', 'FT'); va = S.val_rows(sp, m, 'FT')
        if te is None or not va:
            return None
        v = list(va.values())[0]; th = thresholds(v[1], S.sig(v[2]))['max_acc']
        I.append(te['idx']); Y.append(te['y']); P.append(te['prob']); A.append((te['prob'] >= th).astype(int) == te['y']); Fo.append(np.full(len(te['y']), i))
    return tuple(np.concatenate(x) for x in (I, Y, P, A, Fo))


def main():
    man = pd.read_csv(os.path.join(S.ROOT, 'breast_bundle', 'manifest.csv'), keep_default_na=False)
    rows = []
    for ver, m in MEM.items():
        R = {p: pooled(p, m) for p in PROTO}
        if any(v is None for v in R.values()):
            print('missing runs for', ver); continue
        for p, (idx, y, pr, acc, fo) in R.items():
            g = man.group.to_numpy()[idx]; ug = np.unique(g); rw = {x: np.where(g == x)[0] for x in ug}; r = np.random.RandomState(0); bs = []
            for _ in range(2000):
                j = np.concatenate([rw[x] for x in r.choice(ug, len(ug))]); bs.append(roc_auc_score(y[j], pr[j]))
            fa = [roc_auc_score(y[fo == f], pr[fo == f]) for f in range(5)]
            rows.append(dict(input=ver, protocol=p, n=len(y), auroc_pooled=roc_auc_score(y, pr), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                             auroc_fold_mean=np.mean(fa), auroc_fold_sd=np.std(fa, ddof=1), accuracy=acc.mean()))
        (i1, y1, p1, *_), (i2, y2, p2, *_) = R['leaky'], R['grouped']        # paired difference on the same images
        o1, o2 = np.argsort(i1), np.argsort(i2); assert np.array_equal(i1[o1], i2[o2])
        y, a, b = y1[o1], p1[o1], p2[o2]; g = man.group.to_numpy()[i1[o1]]; ug = np.unique(g); rw = {x: np.where(g == x)[0] for x in ug}
        r = np.random.RandomState(1); dd = []
        for _ in range(2000):
            j = np.concatenate([rw[x] for x in r.choice(ug, len(ug))]); dd.append(roc_auc_score(y[j], a[j]) - roc_auc_score(y[j], b[j]))
        rows.append(dict(input=ver, protocol='leaky - grouped', n=len(y), auroc_pooled=roc_auc_score(y, a) - roc_auc_score(y, b),
                         ci_lo=np.percentile(dd, 2.5), ci_hi=np.percentile(dd, 97.5)))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(S.RES, 'tables', 'wp6_busi_leaky.csv'), index=False)
    pd.set_option('display.width', 200); print(d.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
