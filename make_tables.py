"""Write Supporting Information Tables S1 to S14 to tables/ from data/ and results/."""
import csv as csvlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R, O = HERE / 'results', HERE / 'results' / 'ffv_out'
ARMS = ['explicit', 'collapsed', 'deleted', 'edge_only']
NAME = {'explicit': 'Explicit', 'collapsed': 'Collapsed', 'deleted': 'Deleted', 'edge_only': 'Edge-only'}
load = lambda *p: json.load(open(O.joinpath(*p)))
csv = lambda *p: pd.read_csv(O.joinpath(*p))
split = pd.read_csv(HERE / 'data' / 'ffv_split.csv')
man = json.load(open(HERE / 'data' / 'split_manifest.json'))
f3, f4, f5 = '{:.3f}'.format, '{:.4f}'.format, '{:.5f}'.format
minus = lambda s: s.replace('-', '\u2212')


def signed(v, n=5):
    return minus(f'{v:+.{n}f}')


def tables():
    T = {}
    c = man['counts']
    rows = [['Partition', 'Polymers', 'Scaffold groups', 'Acyclic', 'Nylons', 'Spirobifluorene (families)',
             'Triptycene (families)']]
    for s in ('train', 'select', 'calib', 'test'):
        d = split[split.split == s]
        mo = man['motifs']
        rows.append([{'train': 'Training', 'select': 'Selection', 'calib': 'Calibration', 'test': 'Test'}[s],
                     f'{c[s]:,}', f'{d.group.nunique():,}', str(man['acyclic_by_split'][s]), str(int(d.nylon.sum())),
                     f"{mo['spirobifluorene'][s]['molecules']} ({mo['spirobifluorene'][s]['scaffolds']})",
                     f"{mo['triptycene'][s]['molecules']} ({mo['triptycene'][s]['scaffolds']})"])
    T['S1'] = ('Composition of the four partitions.', rows, [1400, 1100, 1200, 900, 800, 1650, 1590],
               'Seed 42. 7,874 of 7,892 FFV-labelled polymers have exactly two attachment points and were used.')
    T['S2'] = ('Effect of deleting aromatic bonds from message passing, the 7,874 polymers used.',
               [['Metric', 'Value'], ['Bonds that are aromatic', '50.2%'],
                ['Atoms isolated when aromatic bonds are deleted', '34.2%'],
                ['Molecules with at least one isolated atom', '84.1% (6,621 of 7,874)']], [5600, 3040], '')
    rows = [['Representation', 'RGCN layers', 'Dense size', 'Dropout (RGCN, dense)', 'Learning rate', 'Weight decay']]
    for a in ARMS:
        h = min(load(a, 'hpo.json'), key=lambda r: r['val_mae'])['hp']
        rows.append([NAME[a], '-'.join(map(str, h['hidden'])), str(h['ffn']), f"{h['rgcn_dropout']}, {h['ffn_dropout']}",
                     f"{h['lr']:.2e}", f"{h['weight_decay']:.2e}"])
    T['S3'] = ('Selected hyperparameters (20 random trials per representation).', rows,
               [1600, 1700, 1000, 1700, 1320, 1320],
               'Search space. RGCN layers 128-128-256, 256-256, 64-128, 256-512, 128-256-512, 512-512 or 64-128-256; '
               'dense size 32, 64, 128 or 256; dropout 0.1 to 0.4; learning rate 5\u00d710^\u22124^ to '
               '1.5\u00d710^\u22123^ and weight decay 2\u00d710^\u22126^ to 1\u00d710^\u22125^, both log-uniform.')
    m = {NAME[a]: load(a, 'ensemble.json')['test'] for a in ARMS}
    m['Chemprop'] = load('chemprop', 'metrics.json')['chemprop']
    b = load('baselines', 'metrics.json')
    m.update({'Morgan boosting': b['morgan_gbm'], 'Nearest neighbour': b['nearest_neighbour'],
              'Training median': b['constant_train_median']})
    rows = [['Model', 'R^2^ (95% CI)', 'MAE (95% CI)', 'RMSE', 'Median AE', 'Spearman \u03c1', 'Category I (%)']]
    for k, v in m.items():
        r2s = [0.0 if abs(x) < 5e-4 else x for x in (v['r2'], *v['r2_ci'])]
        rows.append([k, minus(f"{r2s[0]:.3f} ({r2s[1]:.3f} to {r2s[2]:.3f})"),
                     f"{v['mae']:.5f} ({v['mae_ci'][0]:.5f} to {v['mae_ci'][1]:.5f})", f4(v['rmse']),
                     f4(v['median_ae']), '\u2013' if k == 'Training median' else f3(v['spearman']),
                     f"{v['category_I_pct']:.1f}"])
    T['S4'] = ('Test-set metrics of every model on the same 1,140 polymers.', rows,
               [1700, 1700, 1800, 850, 900, 850, 840], 'Intervals are from 2,000 bootstrap resamples of 576 scaffold groups.')
    i = split.split.to_numpy() == 'test'
    y, g = split.FFV.to_numpy()[i], split.group.to_numpy()[i]
    preds = {a: csv(a, 'predictions.csv').pred.to_numpy()[i] for a in ARMS}
    preds['chemprop'] = csv('chemprop', 'preds.csv').FFV.to_numpy()[i]
    by = [np.where(g == u)[0] for u in sorted(set(g))]
    rng = np.random.default_rng(0)
    boots = [np.concatenate([by[k] for k in rng.integers(len(by), size=len(by))]) for _ in range(2000)]
    r2 = lambda q, j: 1 - ((y[j] - q[j]) ** 2).sum() / ((y[j] - y[j].mean()) ** 2).sum()
    mae = lambda q, j: np.abs(y[j] - q[j]).mean()
    rows = [['Model minus explicit', '\u0394MAE (95% CI)', '\u0394R^2^ (95% CI)']]
    for k, q in preds.items():
        if k == 'explicit':
            continue
        cells = [NAME.get(k, 'Chemprop')]
        for fn, n in ((mae, 5), (r2, 3)):
            lo, hi = np.percentile([fn(q, j) - fn(preds['explicit'], j) for j in boots], [2.5, 97.5])
            cells.append(f'{signed(fn(q, slice(None)) - fn(preds["explicit"], slice(None)), n)} '
                         f'({signed(lo, n)} to {signed(hi, n)})')
        rows.append(cells)
    T['S5'] = ('Paired differences from the explicit RGCN.', rows, [2200, 3400, 3040],
               'Both models are evaluated on the same resampled scaffold groups.')
    rows = [['Representation', 'Fold MAE, mean \u00b1 SD (15 folds)', 'Ensemble members (repeat-fold)',
             'Dispersion median (calibration)', 'Tercile boundaries']]
    for a in ARMS:
        v = [load(a, 'folds.json')[f'cv{r}_fold{k}']['fold_val_mae'] for r in (1, 2, 3) for k in range(1, 6)]
        e = load(a, 'ensemble.json')
        rows.append([NAME[a], f'{np.mean(v):.5f} \u00b1 {np.std(v, ddof=1):.5f}',
                     ', '.join(n.replace('cv', '').replace('_fold', '-') for n in e['members']),
                     f5(e['dispersion_cutoff_calib_median']),
                     ', '.join(f5(t) for t in e['dispersion_terciles_calib'])])
    T['S6'] = ('Cross-validation, ensemble membership and dispersion cutoffs.', rows, [1500, 2000, 1900, 1500, 1740],
               'Fold MAE is measured on the held-out fold of the training partition. Folds keep scaffold groups '
               'together. No member was trained on selection, calibration or test polymers.')
    p = csv('explicit', 'predictions.csv')
    base = pd.read_csv(O / 'baselines' / 'predictions.csv')
    t = p.merge(base[['id', 'max_similarity_to_train']], on='id')
    t = t[t.split == 'test']
    err = (t.pred - t.FFV).abs()
    s = t.max_similarity_to_train
    rows = [['Tanimoto similarity to nearest training polymer', 'n', 'MAE', 'Median AE']]
    for lab, mask in (('below 0.40', s <= .4), ('0.40 to 0.55', (s > .4) & (s <= .55)),
                      ('0.55 to 0.70', (s > .55) & (s <= .7)), ('above 0.70', s > .7)):
        rows.append([lab, str(int(mask.sum())), f5(err[mask].mean()), f5(err[mask].median())])
    rho = pd.DataFrame({'s': s, 'e': err}).corr('spearman').iloc[0, 1]
    T['S7'] = ('Test error of the explicit model against distance from the training partition.', rows,
               [4200, 900, 1800, 1740],
               f'Morgan fingerprints, radius 2, 1024 bits. Spearman \u03c1 = {minus(f"{rho:.2f}")} (n = 1,140).')
    rows = [['Representation', 'Quantity', 'A or low tercile', 'B or middle tercile', 'C or high tercile', 'D']]
    for a in ARMS:
        sc = csv(a, 'scenarios.csv')
        sc = sc[sc.split == 'test'].merge(csv(a, 'predictions.csv')[['id', 'category']], on='id')
        gs = {k: sc[sc.scenario == k] for k in 'ABCD'}
        rows.append([NAME[a], 'Scenario n'] + [str(len(gs[k])) for k in 'ABCD'])
        rows.append([NAME[a], 'Scenario MAE'] + [f5(gs[k].abs_error.mean()) for k in 'ABCD'])
        rows.append([NAME[a], 'Scenario Category I (%)'] + [f'{100 * (gs[k].category == "I").mean():.1f}' for k in 'ABCD'])
        t = load(a, 'ensemble.json')['test_by_dispersion_tier']
        rows.append([NAME[a], 'Tercile n'] + [str(t[str(k)]['n']) for k in range(3)] + ['\u2013'])
        rows.append([NAME[a], 'Tercile MAE'] + [f5(t[str(k)]['mae']) for k in range(3)] + ['\u2013'])
    T['S8'] = ('Scenarios A to D and dispersion terciles on the test partition.', rows,
               [1600, 2400, 1300, 1300, 1200, 840],
               'A, consensus and consistent. B, consensus only. C, consistent only. D, neither. Consensus uses the '
               'calibration median of Table S6 and terciles use its tercile boundaries.')
    rows = [['Category (absolute error relative to 0.550)', 'n', '% of test set', 'MAE']]
    for k, lab in zip(['I', 'II', 'III', 'IV'], ['I (at most 5%)', 'II (at most 10%)', 'III (at most 20%)', 'IV (above 20%)']):
        d = p[(p.split == 'test') & (p.category == k)]
        rows.append([lab, str(len(d)), f'{100 * len(d) / 1140:.1f}', f4((d.pred - d.FFV).abs().mean())])
    T['S9'] = ('Error categories of the explicit model on the test partition.', rows, [4200, 1200, 1500, 1740], '')
    a1 = pd.read_csv(R / 'nylon_single_atom.csv')
    rows = [['Representation', 'CH~2~ positive (of 709)', 'Carbonyl C positive (of 74)', 'N positive (of 74)',
             'O positive (of 74)', '\u03c1 predicted FFV', '\u03c1 mean \u0394F per CH~2~']]
    for a in ARMS:
        d = a1[a1.arm == a]
        st = load(a, 'nylon_stats.json')
        rows.append([NAME[a]] + [str(int((d[d.atom == k].delta > 0).sum())) for k in ('CH2', 'carbonyl C', 'N', 'O')]
                    + [f3(st['predicted']['spearman']), minus(f3(st['mean_delta_per_CH2']['spearman']))])
    T['S10'] = ('Held-out nylon test for all four representations (37 polyamides).', rows,
                [1600, 1300, 1300, 1050, 1050, 1100, 1240],
                '\u03c1 is the Spearman correlation with methylene spacer length. Every \u03c1 has permutation '
                'p < 0.001. Dataset FFV against spacer length gives \u03c1 = 0.986.')
    rows = [['Representation', 'Pairs', 'n', 'Sign, predictions', 'Sign, masking', 'Majority direction',
             '\u03c1 predictions', '\u03c1 masking']]
    for a in ARMS:
        c = csv(a, 'cf3_pairs.csv')
        free = (c.split_cf3 != 'train') & (c.split_partner != 'train')
        for lab, s in (('CF~3~/CH~3~', c[c.replaced_by == 'CH3']), ('CF~3~/H', c[c.replaced_by == 'H']), ('All', c),
                       ('CF~3~/CH~3~, no training member', c[(c.replaced_by == 'CH3') & free]),
                       ('CF~3~/H, no training member', c[(c.replaced_by == 'H') & free])):
            up = int((s.observed_diff > 0).sum())
            rows.append([NAME[a], lab, str(len(s)), str(int((np.sign(s.predicted_diff) == np.sign(s.observed_diff)).sum())),
                         str(int((np.sign(s.masking_delta) == np.sign(s.observed_diff)).sum())),
                         str(max(up, len(s) - up)),
                         minus(f"{s[['predicted_diff', 'observed_diff']].corr('spearman').iloc[0, 1]:.2f}"),
                         minus(f"{s[['masking_delta', 'observed_diff']].corr('spearman').iloc[0, 1]:.2f}")])
    T['S11'] = ('Exact CF~3~ matched pairs.', rows, [1300, 2200, 600, 1100, 950, 1000, 850, 850],
                'A partner is the canonical structure obtained by replacing CF~3~ with CH~3~ or H. 53 pairs replace '
                'one CF~3~ group, 111 replace two and 2 replace four. 152 CF~3~ polymers, 154 partners, 114 scaffold '
                'groups. Majority direction is the count obtained by always predicting the more frequent sign.')
    t = pd.read_csv(R / 'motif_random_control.csv').sort_values(['motif', 'split', 'id', 'arm'])
    rows = [['Motif', 'Polymer ID', 'Representation', 'Motif \u0394F', 'Random mean \u0394F', 'Random masks positive (%)',
             'Percentile']]
    for r in t[t.split == 'test'].itertuples():
        rows.append([r.motif.capitalize(), str(r.id), NAME[r.arm], signed(r.motif_delta, 4), signed(r.random_mean, 4),
                     f'{100 * r.random_frac_positive:.0f}', f'{100 * r.percentile_signed:.0f}'])
    for (arm, motif), g in t[t.split == 'train'].groupby(['arm', 'motif']):
        rows.append([motif.capitalize(), f'training mean (n = {len(g)})', NAME[arm], signed(g.motif_delta.mean(), 4),
                     signed(g.random_mean.mean(), 4), f'{100 * g.random_frac_positive.mean():.0f}',
                     f'{100 * g.percentile_signed.mean():.0f}'])
    T['S12'] = ('Motif masks against 200 size-matched random connected masks.', rows,
                [1500, 1500, 1250, 1000, 1100, 1300, 990], 'Held-out polymers are listed individually.')
    rows = [['Fragment type', 'Explicit', 'Collapsed', 'Deleted', 'Edge-only']]
    med = {}
    for a in ARMS:
        x = csv(a, 'xai_fragments.csv')
        x = x[(x.split == 'test') & x.random_percentile.notna()]
        med[a] = x.groupby('role').random_percentile.agg(['median', 'size'])
    for role in ('backbone', 'ring_system', 'linker', 'end_group', 'side_chain'):
        rows.append([f"{role.replace('_', ' ').capitalize()} (n = {int(med['explicit'].loc[role, 'size'])})"]
                    + [f"{med[a].loc[role, 'median']:.2f}" for a in ARMS])
    T['S13'] = ('Median percentile of generic fragment masks among 20 size-matched random masks, test polymers.', rows,
                [3200, 1360, 1360, 1360, 1360], 'The percentile compares absolute values of \u0394F.')
    T['S14'] = ('Atom (node) feature vector.',
                [['Feature', 'Encoding', 'Dimensions', 'Values'],
                 ['Atom type', 'one-hot', '17', 'B, C, N, O, F, Si, P, S, Cl, As, Se, Br, Te, I, At, *, other'],
                 ['Degree', 'one-hot', '7', '0 to 6'], ['Formal charge', 'scalar', '1', 'integer'],
                 ['Radical electrons', 'scalar', '1', 'integer'],
                 ['Hybridization', 'one-hot', '6', 'SP, SP2, SP3, SP3D, SP3D2, other'],
                 ['Aromaticity', 'flag', '1', 'set to zero in edge-only'], ['Attached hydrogens', 'one-hot', '5', '0 to 4'],
                 ['CIP code', 'one-hot', '2', 'R, S'], ['Possible stereocentre', 'flag', '1', 'yes or no'],
                 ['Total', '', '41', '']], [2200, 1100, 1100, 4240], '')
    return T


(HERE / 'tables').mkdir(exist_ok=True)
for key, (caption, rows, _, note) in tables().items():
    clean = lambda x: str(x).replace('~', '').replace('^', '')
    with open(HERE / 'tables' / f'Table_{key}.csv', 'w', newline='', encoding='utf-8-sig') as f:
        csvlib.writer(f).writerows([[clean(c) for c in r] for r in rows])
    print(key, caption.replace('~', ''))
