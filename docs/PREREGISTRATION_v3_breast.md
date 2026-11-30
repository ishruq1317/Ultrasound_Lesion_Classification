# Pre-registration v3: breast ultrasound (supersedes v2 for the main study)

Written 2026-11-25, after the topic change approved by the student and **before any model was trained or evaluated on breast data**. Only the data audit (`breast_bundle/DEDUP_REPORT.json`) has been looked at. The SHA-256 of this file is stored in `PREREGISTRATION_v3_breast.sha256`; the student e-mails it to the supervisor to timestamp it. Later changes go in §10 with date and reason. The liver work (v1/v2) becomes a secondary pilot chapter.

## 1. Question
Does feature-preserving transfer learning of vision foundation models, with shortcut control, classify breast lesions (benign vs malignant) better **on hospitals and countries never seen in training** than conventional full fine-tuning of CNN and transformer backbones, without losing in-distribution accuracy?

## 2. Data (all open; audit in `breast_bundle/DEDUP_REPORT.json`)
| Cohort | Country | Lesion images | Patients | Reference | Role |
|---|---|---|---|---|---|
| BUS-BRA | Brazil, 4 scanners | 1,875 (1,268 B / 607 M) | 1,064 | biopsy | development (official patient-wise 5-fold split) |
| BrEaST | Poland | 252 (154 / 98) | 252 | biopsy 197, follow-up 55 | external |
| BUSI-WHU | China | 927 (560 / 367) | 816 | hospital diagnosis | external |
| BUSI | Egypt | 647 (437 / 210) | none (603 near-duplicate groups) | not stated | external |
| BUS-UCLM | Spain | 264 (174 / 90) | 38 | not stated | external (small; stress test) |

Normal images are excluded from the primary endpoint. Audit facts fixed before modelling: BUSI has 320/780 images with a near-duplicate and 6 groups whose near-identical images carry different labels; cross-cohort near-duplicates: 4 images (kept, flagged).

## 3. Input protocols
* **Primary: lesion ROI** = bounding box of the provided lesion mask + 20 % margin, letterboxed to 256 (CADx setting; comparable with Wang 2026 ROI results).
* **Secondary: whole image** (harmonised scan region).

## 4. Proposed method ("FM-Adapt")
1. Encoder chosen by the rule in §5 (single encoder or a CNN+transformer feature hybrid).
2. Linear probe → LP-FT with layer-wise lr decay 0.75 → WiSE-FT interpolation with **α = 0.5 fixed**.
3. Shortcut control: acquisition randomisation (`aug='dr'`) plus **synthetic caliper randomisation** (random "+" marks and dotted lines drawn on 50 % of training images, independent of label).
4. Test-time: image + horizontal flip average; patient-level mean of logits where patient IDs exist (secondary).

## 5. Encoder selection (development data only)
Candidates: ResNet-50, EfficientNetV2-S, ConvNeXt-T (IN-22k), ConvNeXt V2-T, Swin-T (IN-22k), DINOv2 ViT-S/B (registers), DINOv3 ViT-S/B/L and ConvNeXt-T/B, EVA-02-S, SigLIP 2 ViT-B. Frozen features (K7b) → L2 logistic probe, BUS-BRA official 5-fold patient-wise CV, ROI input, mean AUROC. Hybrid (best CNN + best transformer concatenation) chosen only if ≥ best single + 0.005. External cohorts are never read during selection.

## 6. Endpoints
**Primary:** AUROC on each external cohort for a model trained on all BUS-BRA (ROI input), seed-ensembled (5 seeds). Main contrast: FM-Adapt vs full fine-tuning of the same encoder; key comparisons also vs the best full-FT baseline among 8 backbones.
**Secondary:** pooled external AUROC (all four cohorts, cohort-stratified); balanced accuracy, sensitivity and specificity at the BUS-BRA-validation Youden threshold; calibration (ECE, Brier) before/after temperature scaling; leave-one-cohort-out training (train on 4 cohorts, test on the 5th); whole-image protocol; in-distribution BUS-BRA 5-fold CV (non-inferiority, margin −0.02 AUROC).
**Published comparator (same datasets, patient-level splits):** Wang L., *Diagnostics* 2026;16:1537, "Breast Ultrasound AI Under Dataset Shift: A Patient-Leakage-Aware Benchmark": mean external AUROC 0.719 (raw), ViT whole-image 0.666 vs ROI 0.805; best BUS-BRA→BUSI 0.905, BUS-BRA→BUS-UCLM 0.893. Our BUSI results are reported both on all BUSI lesions (comparable) and with near-duplicate groups collapsed (clean).

## 7. Baselines and fairness
Eight full fine-tuning baselines (ResNet-50, VGG-16, DenseNet-121, EfficientNet-B0, EfficientNetV2-S, ConvNeXt-T, Swin-T, DINOv2-S) with the identical recipe and augmentation; learning rate chosen per backbone from {3e-5, 1e-4, 3e-4} on BUS-BRA fold 1 validation. The FM-Adapt strategy is also applied to ResNet-50, ConvNeXt-T and Swin-T (strategy × backbone). Every run is reported.

## 8. Statistics
Paired DeLong tests (AUROC, external cohorts); cluster bootstrap by patient/near-duplicate group (B = 2,000) for differences; McNemar at the fixed threshold; Holm correction within each family (primary: 4 external cohorts × FM-Adapt vs full-FT of the same encoder); Nadeau–Bengio corrected t-test for the in-distribution CV; ECE/Brier with temperature scaling fitted on BUS-BRA validation only. Seeds: 5 (FM-Adapt arms), 3 (baselines).

## 9. Ablations and XAI
Remove one factor at a time from the final configuration: full fine-tuning instead of LP-FT · LP only · no WiSE-FT (α = 1) · no acquisition randomisation · no caliper randomisation · ImageNet-supervised encoder · single encoder vs hybrid · whole image instead of ROI · 224 vs 448 input (budget permitting). Diagnostics: performance on images with vs without calipers (BUS-UCLM `Marks`); linear probe of cohort identity from embeddings; Grad-CAM / Grad-CAM++ / LayerCAM with insertion–deletion faithfulness, CAM energy inside the lesion mask (pointing game vs mask), and a model-randomisation sanity check.

## 10. Change log
| Date | Change | Reason |
|---|---|---|
| 2026-11-25 | Initial registration | Topic switched from liver to breast ultrasound (open multi-country data) |
