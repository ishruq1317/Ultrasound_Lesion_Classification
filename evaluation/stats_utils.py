"""Deterministic statistics used for every claim in the thesis (all operate on saved predictions)."""
import numpy as np
from scipy import stats


# ---------------- confidence intervals ----------------
def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def stratified_bootstrap(y, fn, preds, B=2000, seed=0, alpha=0.05):
    """Class-stratified bootstrap CI of fn(y_b, *preds_b)."""
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    cls = [np.where(y == c)[0] for c in np.unique(y)]
    vals = []
    for _ in range(B):
        i = np.concatenate([rng.choice(ix, len(ix)) for ix in cls])
        try:
            vals.append(fn(y[i], *[np.asarray(p)[i] for p in preds]))
        except Exception:
            pass
    vals = np.asarray(vals, float)
    return np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def paired_bootstrap_diff(y, fn, pa, pb, B=2000, seed=0):
    rng = np.random.RandomState(seed)
    y = np.asarray(y); pa = np.asarray(pa); pb = np.asarray(pb)
    cls = [np.where(y == c)[0] for c in np.unique(y)]
    d = []
    for _ in range(B):
        i = np.concatenate([rng.choice(ix, len(ix)) for ix in cls])
        d.append(fn(y[i], pa[i]) - fn(y[i], pb[i]))
    d = np.asarray(d)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ---------------- paired tests ----------------
def mcnemar_exact(correct_a, correct_b):
    a = np.asarray(correct_a, bool); b = np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(n01, n10), n, 0.5)))
    return dict(a_only=n01, b_only=n10, p=p)


def paired_permutation(y, fn, pa, pb, M=5000, seed=0):
    """Two-sided paired permutation test: randomly swap the two models' predictions per sample."""
    rng = np.random.RandomState(seed)
    y = np.asarray(y); pa = np.asarray(pa); pb = np.asarray(pb)
    obs = fn(y, pa) - fn(y, pb)
    cnt = 0
    for _ in range(M):
        s = rng.rand(len(y)) < 0.5
        if pa.ndim == 1:
            qa, qb = np.where(s, pb, pa), np.where(s, pa, pb)
        else:
            qa, qb = pa.copy(), pb.copy(); qa[s], qb[s] = pb[s], pa[s]
        if abs(fn(y, qa) - fn(y, qb)) >= abs(obs) - 1e-12:
            cnt += 1
    return float(obs), (cnt + 1) / (M + 1)


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N, float); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, float); T2[J] = T
    return T2


def delong(y, pa, pb):
    """DeLong et al. (1988) test for two correlated ROC AUCs (fast midrank form, Sun & Xu 2014)."""
    y = np.asarray(y).astype(int)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for p in (np.asarray(pa, float), np.asarray(pb, float)):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.r_[p[pos], p[neg]])
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    v01, v10 = np.array(v01), np.array(v10)
    S = np.cov(v01) / m + np.cov(v10) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return dict(auc_a=float(aucs[0]), auc_b=float(aucs[1]), z=float(z), p=float(2 * stats.norm.sf(abs(z))))


def delong_ci(y, p, alpha=0.05):
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    pos, neg = y == 1, y == 0; m, n = pos.sum(), neg.sum()
    tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.r_[p[pos], p[neg]])
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v01, v10 = (tz[:m] - tx) / n, 1 - (tz[m:] - ty) / m
    se = np.sqrt(np.var(v01, ddof=1) / m + np.var(v10, ddof=1) / n)
    zc = stats.norm.ppf(1 - alpha / 2)
    return float(auc), float(max(0, auc - zc * se)), float(min(1, auc + zc * se))


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def corrected_resampled_ttest(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected repeated-CV t-test on per-fold metric differences."""
    d = np.asarray(diffs, float); k = len(d)
    if k < 2 or np.var(d, ddof=1) == 0:
        return dict(mean=float(d.mean()), t=np.nan, p=np.nan)
    var = np.var(d, ddof=1) * (1 / k + n_test / n_train)
    t = d.mean() / np.sqrt(var)
    return dict(mean=float(d.mean()), t=float(t), p=float(2 * stats.t.sf(abs(t), k - 1)))


# ---------------- calibration ----------------
def ece_mce(conf, correct, n_bins=15):
    conf = np.asarray(conf); correct = np.asarray(correct, float)
    bins = np.linspace(0, 1, n_bins + 1); ece = 0; mce = 0; rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        gap = abs(correct[m].mean() - conf[m].mean())
        ece += m.mean() * gap; mce = max(mce, gap)
        rows.append((lo, hi, int(m.sum()), float(conf[m].mean()), float(correct[m].mean())))
    return float(ece), float(mce), rows


def brier_multiclass(probs, y):
    probs = np.asarray(probs); K = probs.shape[1]
    oh = np.eye(K)[np.asarray(y)]
    return float(((probs - oh) ** 2).sum(1).mean())


def nll(probs, y):
    probs = np.clip(np.asarray(probs), 1e-12, 1)
    return float(-np.log(probs[np.arange(len(y)), np.asarray(y)]).mean())


def youden_threshold(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    j = np.argmax(tpr - fpr)
    return float(thr[j])
