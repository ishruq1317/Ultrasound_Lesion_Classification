"""Protocol-matched comparison of the final system (F, chosen by the LODO rule) with published in-domain results.

Our numbers are read from results/breast/tables/indomain_benchmarks.csv (B15) and lockbox_indomain_benchmarks.csv (B17), plus the
external lock-box result in results/breast/lockbox/LOCKBOX_RESULTS.json. Published numbers come from literature/sota_breast_us.csv
(DOIs verified). 'matched' says whether the published protocol matches ours (same folds / grouping / pooling); only matched rows
support a 'beats' / 'below' claim. Writes results/breast/tables/benchmark_comparison.csv.
"""
import os, json
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(HERE, '..', 'results', 'breast', 'tables')

ind = pd.read_csv(os.path.join(T, 'indomain_benchmarks.csv')); lb = pd.read_csv(os.path.join(T, 'lockbox_indomain_benchmarks.csv'))
ext = json.load(open(os.path.join(HERE, '..', 'results', 'breast', 'lockbox', 'LOCKBOX_RESULTS.json')))
F = lambda d, **k: d[(d.candidate == 'F') & pd.concat([d[a] == b for a, b in k.items()], axis=1).all(1)].iloc[0]

rows = []
def add(dataset, ours_protocol, ours, published, pub_protocol, matched, verdict):
    rows.append(dict(dataset=dataset, our_protocol=ours_protocol, ours=ours, published=published, published_protocol=pub_protocol, matched=matched, verdict=verdict))

g = F(lb, protocol='lbcv'); gg = F(lb, protocol='lbgcv')
add('GDPH&SYSUCC', "authors' 5 folds (same as HoVer-Trans)",
    f"AUC {g.auroc_fold_mean:.3f}+-{g.auroc_fold_sd:.3f} (pooled {g.auroc_pooled:.3f}, {g.cluster_lo:.3f}-{g.cluster_hi:.3f}); ACC {g.acc_accuracy_mean:.3f} SENS {g.acc_sensitivity_mean:.3f} SPEC {g.acc_specificity_mean:.3f} F1 {g.acc_f1_mean:.3f}",
    'Mo 2023 HoVer-Trans: AUC 0.924+-0.016, ACC 0.893, SENS 0.926, SPEC 0.836, F1 0.916', "authors' 5 folds, image-level", True,
    'higher on all 5 metrics')
add('GDPH&SYSUCC', 'near-duplicate-grouped 5 folds (stricter)',
    f"AUC {gg.auroc_fold_mean:.3f}+-{gg.auroc_fold_sd:.3f} (pooled {gg.auroc_pooled:.3f}, {gg.cluster_lo:.3f}-{gg.cluster_hi:.3f}); ACC {gg.acc_accuracy_mean:.3f} SENS {gg.acc_sensitivity_mean:.3f} SPEC {gg.acc_specificity_mean:.3f} F1 {gg.acc_f1_mean:.3f}",
    'Mo 2023 HoVer-Trans: AUC 0.924+-0.016', "authors' folds (leakier than ours)", False, 'higher even under the stricter protocol')
e = ext['primary']['final_system']
add('GDPH&SYSUCC', 'EXTERNAL: trained on 5 other datasets only, frozen before unblinding (primary set)',
    f"AUC {e['auroc']:.3f} ({e['cluster_boot_ci'][0]:.3f}-{e['cluster_boot_ci'][1]:.3f})", 'Cho 2026 USV-TTA: AUC 0.813', 'external, domain shift', True, 'higher')
w = F(ind, cohort='whu')
add('BUSI-WHU', '10-fold, near-duplicate/patient-grouped, pooled out-of-fold', f"AUC {w.auroc:.3f} ({w.cluster_lo:.3f}-{w.cluster_hi:.3f})",
    'Antu 2026: AUC 0.828-0.834', '10-fold patient-grouped, pooled out-of-fold', True, 'higher')
add('BUSI-WHU', 'as above', f"AUC {w.auroc:.3f} ({w.cluster_lo:.3f}-{w.cluster_hi:.3f})",
    'Al Shafi 2026 (preprint): AUC 0.949+-0.003', 'one grouped partition, 143 test images, 3 seeds', False, 'lower (not protocol-matched)')
b = F(ind, cohort='busi')
add('BUSI', '5-fold, near-duplicate-grouped', f"AUC {b.auroc:.3f} ({b.cluster_lo:.3f}-{b.cluster_hi:.3f})",
    'Chakir 2026 (preprint): AUC 0.887+-0.018', 'group-aware nested CV', True, 'higher')
add('BUSI', 'as above', f"AUC {b.auroc:.3f} ({b.cluster_lo:.3f}-{b.cluster_hi:.3f})",
    'Al-Tam 2026 0.971; Zhou 2024 0.977', 'image-level random split / CV (near-duplicates leak)', False, 'lower (leaky protocols, not comparable)')
r = F(ind, cohort='busbra')
add('BUS-BRA', 'official 5 folds', f"AUC {r.auroc:.3f} ({r.cluster_lo:.3f}-{r.cluster_hi:.3f}); ACC {r.acc_accuracy:.3f} SENS {r.acc_sensitivity:.3f} SPEC {r.acc_specificity:.3f} F1 {r.acc_f1:.3f}",
    'Motta 2026: ACC 0.884, SENS 0.829, SPEC 0.910, F1 0.822 (no AUC)', 'split not stated', False, 'equal (all within 0.002)')
s = F(ind, cohort='breast')
add('BrEaST', '5-fold, grouped, pooled over 252 images', f"AUC {s.auroc:.3f} ({s.cluster_lo:.3f}-{s.cluster_hi:.3f})",
    'Al-Tam 2026: AUC 0.881', 'one 80/20 split within the dataset', False, 'lower point estimate; 0.881 lies inside our CI')
u = F(ind, cohort='uclm'); ue = ind[(ind.cohort == 'uclm') & (ind.candidate == 'E')].iloc[0]
add('BUS-UCLM', '5-fold, grouped', f"AUC {u.auroc:.3f} ({u.cluster_lo:.3f}-{u.cluster_hi:.3f}); E (no size branch) {ue.auroc:.3f}",
    'no binary in-domain benchmark (Koshy 2025 0.962 is 3-class incl. normal, image-level)', '-', False, 'no comparator')

out = pd.DataFrame(rows); out.to_csv(os.path.join(T, 'benchmark_comparison.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
print(out.to_string(index=False))
