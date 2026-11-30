"""Leave-one-country-out table of the final-system candidates and the registered choice (PREREGISTRATION_v3_breast_AMENDMENT2.md s2).

Writes results/breast/tables/final_lodo.csv (AUROC + DeLong 95 % CI per candidate and held-out country) and
results/breast/tables/FINAL_SYSTEM.json (the candidate chosen by the rule, seeds used, and a 'complete' flag that is False while any
planned member / seed is missing; a partial run is only a code test and must not be used for selection).
"""
import os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from stats_utils import delong_ci
import system_lib as S
from geometry_auto import load as load_geo

HELDS = ['busbra', 'breast', 'whu', 'busi', 'uclm']
PLANNED = {'B': 3, 'C': 3, 'D': 3, 'G': 3}          # minimum seeds per member. Amendment 2 s6 allowed B = 2; raised to 3 on
                                                     # 2026-11-26 ~03:00 UTC (PLAN_WIN WP6 item 1, B16b on acc6) before any B16 LODO result was opened


def main():
    geo_dev, _ = load_geo()
    rows, info = [], {}
    for h in HELDS:
        sp = f'lodo_{h}'
        M = S.member(sp, 'C', 'test')
        if M is None:
            print('no runs for', sp); continue
        res = S.candidates(sp, 'test', geo_dev.loc[M['idx'], S.GEO], geo_dev)
        idx, y, cand, inf = res; info[h] = inf
        for c, p in cand.items():
            a, lo, hi = delong_ci(y, p)
            rows.append(dict(held_out=h, candidate=c, n=len(y), auroc=a, ci_lo=lo, ci_hi=hi))
    d = pd.DataFrame(rows)
    piv = d.pivot(index='candidate', columns='held_out', values='auroc')
    full = piv.dropna()                                    # candidates available for every held-out country
    mean = full.mean(1).to_dict() if full.shape[1] == len(HELDS) else {}
    sel = S.choose({c: v for c, v in mean.items() if c != 'G'}) if mean else None
    complete = bool(mean) and all(all(len(info[h]['seeds'].get(m, [])) >= k for m, k in PLANNED.items()) for h in HELDS)
    d.to_csv(os.path.join(S.RES, 'tables', 'final_lodo.csv'), index=False)
    out = dict(selected=sel, complete=complete, mean_lodo_auroc={k: round(v, 4) for k, v in mean.items()},
               rule='highest unweighted mean LODO AUROC over 5 countries; within 0.002 the simplest wins (D, C, B, A, E, F)',
               seeds={h: info[h]['seeds'] for h in info}, F_coef={h: info[h].get('F_coef') for h in info},
               note='G (whole-image member) is not a candidate by itself; it only enters F')
    json.dump(out, open(os.path.join(S.RES, 'tables', 'FINAL_SYSTEM.json'), 'w'), indent=1)
    pd.set_option('display.width', 200)
    print(piv.round(3).assign(mean=piv.mean(1).round(3)).to_string())
    print(json.dumps({k: out[k] for k in ('selected', 'complete', 'mean_lodo_auroc')}, indent=1))
    if not complete:
        print('PARTIAL: some planned members/seeds are missing -> code test only, not a selection.')


if __name__ == '__main__':
    main()
