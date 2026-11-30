# Amendment 1 to PREREGISTRATION_v3_breast.md: post-hoc "FM-Adapt v2"

Written 2026-11-25 (Bangladesh time), **after** the B8 results (external AUROCs of the v3.0 primary model) had been seen.
The original pre-registration stays unchanged (SHA-256 `127152038836978dd1ca408d3a5c5402e10fda7358b568644a359fbf3efe424b`). The v3.0 primary result is still reported first and as registered. Everything below is **exploratory**. It becomes confirmatory only through the lock-box test in §4. This file's own SHA-256 goes into `PREREGISTRATION_v3_breast_AMENDMENT1.sha256` before any v2 model is trained.

## 1. What the diagnostics showed (no preprocessing bug)
Checks (scripts in `local_analysis/`, notes in the thesis):
- masks are present for all 3,965 lesions, and image and mask sizes match (4 BUS-UCLM masks were resized);
- the WHU label column `Benign(0)/malignant(1)` gives 560/367, the published count;
- ROI crops were inspected visually for all 5 cohorts.

Causes found:
1. **Shape shortcut through letterboxing.** The bounding-box height/width ratio alone predicts malignancy with AUROC 0.79 on BUS-BRA, but only 0.57 on BUSI-WHU and 0.68 on BrEaST. The letterboxed ROI writes this ratio into black bars (about 25 % of each crop). The v3.0 model's score correlates with the ratio (Spearman 0.61 on WHU, 0.64 on BrEaST).
2. **WHU is intrinsically harder.** A frozen DINOv3 ViT-L logistic probe gives these in-domain 5-fold group-CV AUROCs:

   | Cohort | AUROC |
   |---|---|
   | WHU | 0.82 |
   | BUSI | 0.95 |
   | BUS-BRA | 0.90 |

3. **Strong site signature.** The cohort of an image is identified from frozen features with 92.5 % accuracy.
4. **Single-country training transfers worse.** Frozen-probe AUROC improves when training on the other four cohorts instead of BUS-BRA alone (WHU 0.69 → 0.74, BrEaST 0.76 → 0.80).
5. **WiSE-FT (α = 0.5) lowered external AUROC.** This comes from the pre-registered ablation "no WiSE-FT": LP-FT alone was better on 4/4 cohorts, significantly on WHU and BUS-UCLM.

## 2. FM-Adapt v2 (fixed now, no further variants)
* Input `sq`: a square lesion-centred window.
  - Side: 1.4 × the longest mask-box side.
  - Placement: shifted to stay inside the image.
  - Intensity: same percentile stretch as before.
  - Build: `src/add_square_roi.py`; the `roi`/`whole` arrays are verified byte-identical.
* LP → LP-FT with LLRD 0.75. No WiSE-FT (α = 1).
* Augmentation, schedule and encoder are unchanged: 'dr' + synthetic calipers, DINOv3 ViT-L/16, 3 seeds.
* **Multi-country training** on the labelled lesions of all cohorts available for a given evaluation (below).

## 3. Exploratory evaluation (validation only, because these cohorts have been seen)
* **Leave-one-country-out over the 5 cohorts:** train on 4, test on the 5th. Validation = 15 % group-disjoint split of the training cohorts.
* **Comparators under identical data and `sq` input:**
  - full fine-tuning of DINOv3 ViT-L;
  - the 2 best full-FT baselines from B10a, chosen by mean BUS-BRA 5-fold CV AUROC (fixed rule, decided before B10a results are seen);
  - the v3.0 recipe on `sq` (the WiSE output of the same v2 runs);
  - v2 without `sq` (the LP-FT output of the pre-registered B9a leave-one-cohort-out runs on `roi`).

  Together these separate the input change from the training-data change. Notebooks: B12a (v2), B12b (full-FT DINOv3), B12c (baselines).
* Statistics as in §8 of the registration: DeLong, cluster bootstrap, Holm over the 5 held-out countries.
* All results are labelled "post-hoc".
* **The two baselines** (fixed by the rule above, `results/breast/tables/b12_baselines.json`):
  - ConvNeXt-T, mean BUS-BRA CV AUROC 0.923;
  - DenseNet-121, 0.917.

## 3b. Choosing the final system (fixed before any B12 result exists)
* **Candidates.** All are trained under identical leave-one-country-out conditions on the `sq` input, 3 seeds each, seed-averaged:
  - (A) v2;
  - (B) full-FT DINOv3 ViT-L;
  - (C) full-FT ConvNeXt-T;
  - (D) full-FT DenseNet-121;
  - (E) the equal-weight ensemble of A–D (mean of their probabilities).
* **Rule.** The final system is the candidate with the highest unweighted mean AUROC over the 5 held-out countries.
  - If two candidates are within 0.002 of each other, the simpler one is chosen: a single model before the ensemble, and fewer parameters first.
* **Reporting.** The final system's lock-box result is reported as the key secondary endpoint:
  - AUROC with a cluster-bootstrap 95 % CI;
  - comparison with every single model and with both radiologists.
* **Primary contrast unchanged.** The registered primary contrast (§4: v2 vs full-FT DINOv3) stays exactly as registered.
* **Why this section was added.** The v3.0 results already showed full-FT baselines ahead of FM-Adapt externally (`external_auroc_pivot.csv`). The final system is therefore chosen by a fixed rule on held-out countries, not by preference.

## 4. Confirmatory lock-box
* **Cohort:** a breast-US cohort that has never been opened: **GDPH&SYSUCC** (Guangdong Provincial People's Hospital + Sun Yat-sen University Cancer Center, China; Mo et al., IEEE TMI 2023; 2,405 images, benign/malignant), subject to download.
* **Preprocessing:** labels are not read before the final models are frozen. Preprocessing is fixed after viewing images only (no masks are provided, so either the whole-image protocol or an automatic lesion box, decided and recorded here before evaluation).
* **Final models:** trained on all 5 cohorts. They are evaluated once:
  - v2;
  - full-FT DINOv3;
  - the 2 best baselines;
  - the v3.0 recipe trained on the same 5 cohorts.
* **Primary confirmatory contrast:** v2 vs full-FT DINOv3 on the lock-box (paired DeLong, cluster bootstrap if patient IDs exist).

## 4b. Lock-box details (fixed 2026-11-25, after viewing images and file counts only; no model has seen it)
* **Source.** The official OneDrive link is dead (GitHub issue yuhaomo/HoVerTrans#7). Files come from the Kaggle mirror `muhardaf/sysucc-and-gdph` (licence "unknown"). It has 2,405 PNG images in folders GDPH (846) and SYSUCC (1,559) plus `BIRADS_FOLD.xlsx`, which holds two readers' BI-RADS and the authors' folds. File counts match the paper (886 benign / 1,519 malignant).
* **Blinding.**
  - `src/build_lockbox_bundle.py` gives every image a random anonymous ID (`lockbox_bundle/`, no labels).
  - Labels and BI-RADS live only in `lockbox_sealed/SEALED_key.csv` (SHA-256 `1f3644864f368808a5994db0cc9b6043ad883bd7230257ed2994b4546448a10f`). They are read once, by the final evaluation script, after all models are frozen.
* **Data quality, found before evaluation.**
  - 82 groups of byte-identical images (167 images). A label check made during this audit (the same QA as the BUSI conflict check) shows that 19 of these groups carry both labels.
  - 896 images have a near-duplicate (pHash H ≤ 6; 1,942 groups).
  - Against the 5 development cohorts: 0 byte-identical images, 1 near-duplicate.
* **Primary lock-box set.** One image per byte-identical group. Byte-identical groups with conflicting labels are excluded. Uncertainty comes from a cluster bootstrap over near-duplicate groups. Secondary: all 2,405 images.
* **Lesion localisation.** A lesion segmentation model is trained only on the masks of the 5 development cohorts, with its quality reported by leave-one-cohort-out Dice/IoU. Its largest predicted component gives the box for the `sq` crop. Secondary: the whole-image protocol.
  - Implementation (notebook B13, `src/b13_lesion_seg.py`, fixed before any lock-box prediction is looked at):
    - model: U-Net on a ConvNeXt-T encoder (ImageNet-22k) applied to the harmonised `whole` 256 × 256 image;
    - masks mapped onto `whole` by `src/build_seg_bundle.py`;
    - training: BCE + Dice, 30 epochs, best epoch by Dice on a 15 % group-disjoint validation subset;
    - inference: mean of the image and its horizontal flip.
  - Box rule: largest connected component of probability ≥ 0.5. If no pixel reaches 0.5, the threshold becomes 0.5 × the image's maximum.
  - The box is mapped back to original pixels through the inverse of the `whole` crop and letterbox. The `sq` crop is then built by the same `square_crop` function as for the development cohorts.
  - Only the model trained on all 5 cohorts is applied to the lock-box.
* **Radiologist comparison.** Ordinal BI-RADS (2 < 3 < 4a < 4b < 4c < 5) per reader. The AUROC uses that ordinal score; sensitivity and specificity use the threshold BI-RADS ≥ 4a. The models are compared at the readers' sensitivity and specificity.

## 5. Change log
| Date | Change | Reason |
|---|---|---|
| 2026-11-25 | Amendment 1 (this file) | Post-hoc diagnostics of v3.0 external results (§1); original registration unchanged |
| 2026-11-25 | Added §4b (lock-box source, blinding, duplicate handling, lesion localisation, radiologist comparison) | Official link dead; mirror audited (counts and duplicates only) before any model saw the lock-box |
| 2026-11-25 | §4b: lesion-finder implementation and box rule | Written before the lesion finder was trained |
| 2026-11-25 | §3: the two baselines named; §3b: rule for choosing the final system (A–E) | Written after B10a (v3.0 protocol) results, before any B12 (leave-one-country-out, `sq`) result exists |
