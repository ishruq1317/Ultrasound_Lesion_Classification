"""Build lesionstack/ultrasound_check.npz: the check that rejects pictures that are not breast ultrasound scans.

Features = texture statistics of the harmonised image: channel mean and std of the feature maps after the first stage of the
whole-image member G (192 values). The check is the Mahalanobis distance of an image's statistics from those of all development
images (5 datasets, normals included; Ledoit-Wolf covariance). The threshold is set without the external test: each development
dataset is scored by a check fitted on the other four, and the threshold is the 99th percentile of those held-out distances
(about 1 in 100 scans from an unseen dataset is rejected; the largest held-out distance let some dark photos through). No labels
are read.

python evaluation/build_ultrasound_check.py --model <release model folder> --manifest breast_bundle/manifest.csv
(raw images in data/Breast_US/ or BREAST_RAW, folder names as in training/build_breast_bundle.py)
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.covariance import LedoitWolf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from lesionstack.models import LesionNet                                       # noqa: E402
from lesionstack.pipeline import US_CHECK, _load, read_image, texture_stats   # noqa: E402
from lesionstack.preprocess import S, harmonise                                # noqa: E402

DIRS = dict(BUSBRA='BUS-BRA/extracted/BUSBRA', BrEaST='BrEaST/extracted/BrEaST-Lesions_USG-images_and_masks',
            BUSI='BUSI/extracted/Dataset_BUSI_with_GT', WHU='BUSI-WHU/extracted',
            UCLM='BUS-UCLM/extracted/BUS-UCLM Breast ultrasound lesion segmentation dataset/BUS-UCLM')


def distance(X, fit):
    d = X - fit.mean(0)
    return np.sqrt(np.einsum('ij,jk,ik->i', d, LedoitWolf().fit(fit).precision_, d))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--raw', default=os.environ.get('BREAST_RAW', os.path.join(HERE, '..', 'data', 'Breast_US')))
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model, 'config.json')))
    g = cfg['members'][cfg['whole_member']]
    G = _load(LesionNet(g['backbone']), os.path.join(a.model, g['file']))
    man = pd.read_csv(a.manifest, keep_default_na=False)
    F = np.array([texture_stats(G, harmonise(read_image(os.path.join(a.raw, DIRS[r.cohort], r.file)), S))  # one at a time: ~0.1 s per image on CPU
                  for r in man.itertuples()])
    coh = man.cohort.values
    held = np.concatenate([distance(F[coh == c], F[coh != c]) for c in np.unique(coh)])
    np.savez(US_CHECK, mean=F.mean(0).astype(np.float32), precision=LedoitWolf().fit(F).precision_.astype(np.float32),
             threshold=float(np.quantile(held, 0.99)), member_sha256=g['source_sha256'], n_images=len(F))
    print(f'{len(F)} development images; held-out distance median {np.median(held):.1f}, 99th percentile {np.quantile(held, 0.99):.1f} = threshold, max {held.max():.1f}')
    print('saved', US_CHECK)
