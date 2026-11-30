# Amendment 2 to PREREGISTRATION_v3_breast.md: protocol-matched benchmarks and a size-aware final system

Written 2026-11-26 (Bangladesh time). At this point, the following had been seen:
* the v3.0 results (B8);
* the full-fine-tuning baselines (B10a);
* B12c seeds 42 and 123 (two CNN baselines, leave-one-country-out on `sq`);
* the lesion finder (B13).

No B12a, B12b, B14, B15 or B16 result exists, and the lock-box is still sealed.
The original registration (SHA-256 `127152038836978dd1ca408d3a5c5402e10fda7358b568644a359fbf3efe424b`) and Amendment 1 (rev 4, `2e741506e91d5ceb57de5d62cf9e7819484dd0c93d1e9781a63f65267ab003d9`) are unchanged. Wherever this amendment does not say otherwise, they still apply.
This file's SHA-256 is recorded in `PREREGISTRATION_v3_breast_AMENDMENT2.sha256` before any job governed by it is started.

## 1. Post-hoc diagnostics that motivate this amendment
Script: `local_analysis/diagnose_whu_size.py`. Outputs: `results/breast/tables/diag_*`. They use development-cohort labels and existing predictions, so they are exploratory.

1. **No data defect in BUSI-WHU.** The xlsx mask area and image area match the files for 927/927 rows. All images are grey-scale. No patient carries both labels. Counts are 560 benign / 367 malignant.
2. **The published BUSI-WHU and BrEaST classification results are in-domain.** Al-Tam 2026 labels its results "external", but it trained on each dataset's own 80 %. No paper trains elsewhere and tests on all of BUSI-WHU or BrEaST (`literature/whu_breast_protocols.md`). External and in-domain results are therefore reported separately, and each is compared only with results from the same protocol.
3. **The lesion-centred crops (`roi`, `sq`) remove lesion size.**
   - Mask area as a fraction of the scan area predicts malignancy with AUROC 0.67–0.77 in every cohort; WHU 0.735 (`diag_geometry_auroc.csv`).
   - A stacker on [model logit, area fraction, aspect, depth], fitted on training-country validation rows, raised held-out AUROC by about +0.01 on WHU, BrEaST and BUS-BRA (`diag_geometry_stacker.csv`).
4. **Frozen-feature ceilings** (`diag_frozen_probes.csv`, `diag_indomain_lower_bound.csv`):
   - in-domain WHU about 0.85;
   - BrEaST in-domain is worse than transfer (0.79 against 0.85);
   - per-site feature standardisation does not help.

## 2. Final system: candidates and rule (replaces Amendment 1 §3b; the rule itself is unchanged)
**Members.** All are trained with leave-one-country-out over the 5 development cohorts, using every available seed:
* A: FM-Adapt v2 (LP-FT, `sq`, DINOv3 ViT-L/16). Included only if B12a delivers.
* B: full fine-tuning of DINOv3 ViT-L/16 on `sq`.
* C: full fine-tuning of ConvNeXt-T on `sq`.
* D: full fine-tuning of DenseNet-121 on `sq`.
* G: full fine-tuning of ConvNeXt-T on the harmonised `whole` image. This is new: it supplies context and lesion size.

**Geometry features.** Three features come from the automatic lesion finder (B13), never from radiologists' masks:
* the largest connected component of probability ≥ 0.5 (fallback as in Amendment 1 §4b);
* log(component pixels / non-zero pixels of `whole`);
* log(box height / box width);
* depth = centroid row relative to the scan region's first and last non-zero rows.

Development rows use the leave-one-cohort-out probability maps (`probs_lodo_<cohort>.npz`). Lock-box rows use `probs_all5_lockbox.npz`.

**Candidates.**
* B, C, D: single models (A as well, if available).
* E: equal-weight mean of the probabilities of the `sq` members (A, if available, B, C, D).
* F: logistic stacker (`StandardScaler`, `LogisticRegression(C=1)`) on 5 inputs:
  - the mean logit of E's members;
  - the logit of G;
  - the three geometry features.

**Fitting F.**
* It is fitted only on the validation rows of the training countries, never on the held-out country.
* Rows come from every seed that all members share (at least seed 42). For each such seed, the members' logits come from that seed's runs, and the rows are pooled over seeds.
* At test time each member's logit is its mean over all of its seeds.

**Rule.**
* The final system is the candidate with the highest unweighted mean leave-one-country-out AUROC over the 5 cohorts.
* Within 0.002, the simpler candidate wins. The order of simplicity is: single model before E, E before F, and fewer parameters first.
* The registered primary lock-box contrast (v2 against full-FT DINOv3, Amendment 1 §4) is unchanged.

## 3. Protocol-matched in-domain benchmarks (new; secondary)
**Splits.**
* BUSI-WHU: 10-fold `StratifiedGroupKFold` over `group` (patient + near-duplicate groups), `random_state=2026`.
* BrEaST, BUSI, BUS-UCLM: 5 folds with the same procedure.
* BUS-BRA: the official patient-wise folds `cv1`–`cv5`.
* For a fold *i*: test = fold *i*, validation = fold (*i*+1) mod K, training = the rest.

**Models.** Every member of §2 (B, C, D, G) is fine-tuned inside the cohort (arm `XFT`) from the checkpoint of the leave-that-cohort-out model. The starting model has therefore never seen the cohort.
* Settings: 20 epochs, learning rate 0.3 × the member's registered rate, 1 warm-up epoch, EMA 0.99, seed 42.
* The starting model itself is a selectable candidate (`keep_init`), so small cohorts can keep the transferred model.

**System.** The in-domain system is the one the §2 rule selected (E or F, or a single model), rebuilt from the XFT members. F's stacker is fitted on each fold's validation rows. No per-dataset choice is made.

**Metrics.**
* Pooled out-of-fold AUROC with a 95 % cluster-bootstrap CI over `group`.
* Accuracy, sensitivity, specificity and F1 at two thresholds, each chosen on the fold's validation rows: maximum accuracy, and Youden.

**Comparators.** Each is reported with its protocol and test-set size.

| Dataset | Comparator | Protocol |
|---|---|---|
| BUSI-WHU | Antu 2026, 10.1007/s10278-026-02295-2: AUC 0.828–0.834 | patient-grouped 10-fold CV |
| BUSI-WHU | Al Shafi 2026, arXiv 2603.01295 (preprint): AUC 0.949 | single grouped 70/15/15 split, 143 test images |
| BUSI-WHU | Al-Tam 2026, 10.3390/diagnostics16040622: AUC 0.870 | 80/20 within dataset, balanced |
| BrEaST | Al-Tam 2026: AUC 0.881 | 80/20 within dataset |
| BUS-BRA | Motta 2026, 10.1016/j.ultrasmedbio.2026.07.004: acc 88.38, sens 82.90, spec 91.00, F1 82.18 | split not stated |
| BUSI | Chakir (SSRN preprint 10.2139/ssrn.7331273): AUROC 0.887 | group-aware nested CV |
| BUSI | Zhou 2024, 10.1016/j.acra.2023.08.006: 0.977 | image-level CV, leaky |

## 4. Final models and the lock-box (Amendment 1 §4 and §4b, completed)
**Final models (B14).** Members A, B, C, D and G are trained on all 5 cohorts (split `all5`, 15 % group-disjoint validation), seeds 42, 123 and 456.
* "v3.0 recipe" on the lock-box = the WiSE output of the FM-Adapt `sq` runs (as Amendment 1 §3 already defined it for the exploratory stage). The separate `roi` FM-Adapt runs are dropped for compute.
* The F stacker for the lock-box is fitted on the `all5` validation rows (seeds 42, 123 and 456 pooled).

**Freeze, then unblind.**
1. Every candidate's lock-box probabilities are written to `results/breast/lockbox/PREDICTIONS_FROZEN.csv`.
2. Its SHA-256 and the UTC time are recorded, and the user is told the hash.
3. Only then does `lockbox_eval.py unblind` verify the frozen file's hash and the sealed key's hash, read the key once, and apply Amendment 1 §4b:
   - primary set and all-2,405 set;
   - cluster bootstrap over near-duplicate groups;
   - primary contrast v2 against full-FT DINOv3 (paired DeLong);
   - the final system;
   - every single model;
   - both radiologists: ordinal BI-RADS AUROC, and sensitivity and specificity at ≥ 4a;
   - each model at each reader's operating point.
4. Nothing is changed afterwards.

## 5. GDPH&SYSUCC under the authors' protocol (after unblinding only)
* After step 3 of §4, the lock-box labels and the authors' folds (`BIRADS_FOLD.xlsx`) may be used for an in-domain comparison with HoVer-Trans (Mo et al., IEEE TMI 2023, 10.1109/TMI.2023.3236011: AUC 0.924, accuracy 0.893, sensitivity 0.926, specificity 0.836).
* Two protocols are used:
  - the authors' folds;
  - group-aware folds over the near-duplicate groups (stricter).
* The members of §2 are fine-tuned from the `all5` checkpoints with the §3 settings.
* This is labelled "in-domain, protocol-matched", never "external".

## 6. Compute deviations (stated in advance)
* DINOv3 ViT-L leave-one-country-out runs use 2 seeds (42 and 789), plus 3 more if acc3 ever runs B12b. The CNN members and G use 3 seeds (42, 123 and 456).
* B9a, B9b, B9c and B10b (registered secondary analyses) are run only if quota remains. Otherwise they are reported as "not run (compute)".
* If a job fails twice, it is reported as failed rather than replaced by a different method.

## 7. Change log
| Date | Change | Reason |
|---|---|---|
| 2026-11-26 | Amendment 2 (this file) | §1 diagnostics. External and in-domain comparisons are separated. Size-aware member G and stacker F are added. The final-model list and freeze procedure are fixed. |
