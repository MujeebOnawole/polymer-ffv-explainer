"""Bootstrap intervals over scaffold groups for the scenario and CF3 comparisons (from results/)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
o = str(HERE / 'results' / 'ffv_out') + '/'
groups = pd.read_csv(HERE / 'data' / 'ffv_split.csv').group.to_numpy()

for arm in ['explicit', 'collapsed', 'deleted', 'edge_only']:
    sc = pd.read_csv(o + arm + '/scenarios.csv')
    sc = sc[sc.split == 'test']
    g = groups[sc.row]
    by = [np.where(g == u)[0] for u in sorted(set(g))]
    e, s = sc.abs_error.to_numpy(), sc.scenario.to_numpy()
    rng = np.random.default_rng(0)
    boots = [np.concatenate([by[k] for k in rng.integers(len(by), size=len(by))]) for _ in range(2000)]
    for a, b in [(['A', 'B'], ['C', 'D']), (['A'], ['B']), (['C'], ['D'])]:
        f = lambda j: e[j][np.isin(s[j], b)].mean() - e[j][np.isin(s[j], a)].mean()
        ci = np.nanpercentile([f(j) for j in boots], [2.5, 97.5])
        print(f'{arm}: MAE {"".join(b)} minus {"".join(a)} {f(np.arange(len(sc))):+.5f} CI {ci.round(5)}')

for arm in ['explicit', 'collapsed', 'deleted', 'edge_only']:
    c = pd.read_csv(o + arm + '/cf3_pairs.csv')
    for name, s in [('CH3', c[c.replaced_by == 'CH3']), ('H', c[c.replaced_by == 'H']), ('all', c)]:
        a = s[['observed_diff', 'predicted_diff', 'masking_delta']].to_numpy()
        by = list(s.reset_index(drop=True).groupby('group').indices.values())
        rng = np.random.default_rng(0)
        v = []
        for _ in range(2000):
            j = np.concatenate([by[k] for k in rng.integers(len(by), size=len(by))])
            rp, rm = spearmanr(a[j, 0], a[j, 1]).statistic, spearmanr(a[j, 0], a[j, 2]).statistic
            sp, sm = (np.sign(a[j, 1]) == np.sign(a[j, 0])).mean(), (np.sign(a[j, 2]) == np.sign(a[j, 0])).mean()
            v.append((rp, rm, rp - rm, sp - sm))
        lo, hi = np.percentile(v, [2.5, 97.5], axis=0)
        rp, rm = spearmanr(a[:, 0], a[:, 1]).statistic, spearmanr(a[:, 0], a[:, 2]).statistic
        print(f'{arm:9s} {name:3s} n={len(s)} rho_pred {rp:.2f} [{lo[0]:.2f},{hi[0]:.2f}] rho_mask {rm:.2f} [{lo[1]:.2f},{hi[1]:.2f}] '
              f'diff [{lo[2]:.2f},{hi[2]:.2f}] signdiff [{lo[3]:.2f},{hi[3]:.2f}]')
