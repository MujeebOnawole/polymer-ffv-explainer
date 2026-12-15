"""Full FFV retrain. Every step saves its result and is skipped if the result exists, so a run
that stops can be resumed.

Env: DATA (folder with ffv_split.csv), OUT, PREV (earlier output to resume from), ARMS,
     T_END (unix time; no new step starts that would pass it), SMOKE=1 (tiny test run)."""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ffv_lib as L

DATA = os.environ.get('DATA', HERE)
OUT = os.environ.get('OUT', 'ffv_out')
SMOKE = os.environ.get('SMOKE') == '1'
ARMS = os.environ.get('ARMS', 'explicit' if SMOKE else ','.join(L.ARMS)).split(',')
T_END = float(os.environ.get('T_END', 'inf'))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
N_TRIALS, HPO_EPOCHS, CV_EPOCHS = (2, 1, 1) if SMOKE else (20, 100, 150)
REPEATS, FOLDS, N_RANDOM = (1 if SMOKE else 3), 5, (3 if SMOKE else 20)
SPACE = {'hidden': [[128, 128, 256], [256, 256], [64, 128], [256, 512], [128, 256, 512], [512, 512], [64, 128, 256]],
         'ffn': [32, 64, 128, 256], 'ffn_dropout': [.1, .2, .3, .4], 'rgcn_dropout': [.1, .2, .3, .4]}
longest = {}


class OutOfTime(Exception):
    pass


def timed(kind, fn):
    if time.time() + longest.get(kind, 0) > T_END:
        raise OutOfTime(kind)
    t = time.time()
    result = fn()
    longest[kind] = max(longest.get(kind, 0), time.time() - t)
    return result


def path(*p):
    full = os.path.join(OUT, *p)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    return full


def save_json(obj, *p):
    f = path(*p)
    json.dump(obj, open(f + '.tmp', 'w'), indent=2, default=float)
    os.replace(f + '.tmp', f)


def load_json(*p):
    return json.load(open(path(*p)))


def sha(f):
    return hashlib.sha256(open(f, 'rb').read()).hexdigest()


if os.environ.get('PREV'):
    shutil.copytree(os.environ['PREV'], OUT, dirs_exist_ok=True)
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(DATA, 'ffv_split.csv'))
manifest = json.load(open(os.path.join(DATA, 'split_manifest.json')))
assert sha(os.path.join(DATA, 'ffv_split.csv')) == manifest['split_sha256'], 'split file does not match its manifest'
if SMOKE:
    df = pd.concat([d.sample(min(len(d), 150), random_state=0) for _, d in df.groupby('split')]).sort_index()
    df = df.reset_index(drop=True)
y = df.FFV.to_numpy(np.float32)
split = df.split.to_numpy()
groups = df.group.to_numpy()
idx = {s: np.where(split == s)[0] for s in ('train', 'select', 'calib', 'test')}
RANGE = float(y[idx['train']].max() - y[idx['train']].min())   # training data only
mols = [L.mol_from(s) for s in df.SMILES]


def group_folds(members, k, seed):
    """Disjoint folds of whole groups with similar molecule counts."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups[members])))
    rng.shuffle(uniq)
    sizes = pd.Series(groups[members]).value_counts()
    folds, fill = [set() for _ in range(k)], [0] * k
    for g in sorted(uniq, key=lambda g: -sizes[g]):
        j = int(np.argmin(fill))
        folds[j].add(g)
        fill[j] += sizes[g]
    return [members[np.isin(groups[members], list(f))] for f in folds]


def hpo(arm, graphs):
    f = path(arm, 'hpo.json')
    trials = load_json(arm, 'hpo.json') if os.path.exists(f) else []
    inner = group_folds(idx['train'], 10, 7)[0]
    fit = np.setdiff1d(idx['train'], inner)
    rng = np.random.default_rng(1)
    for t in range(N_TRIALS):
        hp = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        hp['lr'] = float(np.exp(rng.uniform(np.log(5e-4), np.log(1.5e-3))))
        hp['weight_decay'] = float(np.exp(rng.uniform(np.log(2e-6), np.log(1e-5))))
        if t < len(trials):
            continue
        _, mae, epoch = timed('hpo', lambda: L.train(hp, arm, graphs, y, fit, inner, DEVICE, HPO_EPOCHS, 10))
        trials.append({'hp': hp, 'val_mae': mae, 'best_epoch': epoch})
        save_json(trials, arm, 'hpo.json')
        print(f'[{arm}] trial {t + 1}/{N_TRIALS} val MAE {mae:.5f} (epoch {epoch})', flush=True)
    return min(trials, key=lambda r: r['val_mae'])['hp']


def cross_validate(arm, graphs, hp):
    for r in range(REPEATS):
        for k, val in enumerate(group_folds(idx['train'], FOLDS, 42 * (r + 1))):
            name = f'cv{r + 1}_fold{k + 1}'
            if os.path.exists(path(arm, 'preds', name + '.npy')):
                continue
            fit = np.setdiff1d(idx['train'], val)

            def one():
                model, mae, epoch = L.train(hp, arm, graphs, y, fit, val, DEVICE, CV_EPOCHS, 15, seed=42 + r * FOLDS + k)
                torch.save(model.state_dict(), path(arm, 'models', name + '.pt'))
                save_json({'fold_val_mae': mae, 'best_epoch': epoch}, arm, 'models', name + '.json')
                np.save(path(arm, 'preds', name + '.npy'), L.predict(model, graphs, DEVICE))
                print(f'[{arm}] {name} fold MAE {mae:.5f} (epoch {epoch})', flush=True)

            timed('cv', one)


def category(pred, true):
    e = np.abs(pred - true) / RANGE
    return np.select([e <= .05, e <= .10, e <= .20], ['I', 'II', 'III'], 'IV')


def metrics(pred, i, seed=0, n_boot=2000):
    """Test metrics with a bootstrap over whole groups (scaffold families)."""
    t, p = y[i], pred[i]
    out = {'n': len(i), 'n_groups': int(len(set(groups[i]))), 'r2': 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum(),
           'mae': np.abs(t - p).mean(), 'rmse': np.sqrt(((t - p) ** 2).mean()), 'median_ae': np.median(np.abs(t - p)),
           'spearman': stats.spearmanr(t, p).statistic if np.ptp(p) > 0 else 0.0,
           'category_I_pct': 100 * (category(p, t) == 'I').mean()}
    by = [np.where(groups[i] == g)[0] for g in sorted(set(groups[i]))]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        j = np.concatenate([by[k] for k in rng.integers(len(by), size=len(by))])
        boot.append((1 - ((t[j] - p[j]) ** 2).sum() / ((t[j] - t[j].mean()) ** 2).sum(), np.abs(t[j] - p[j]).mean()))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    out['r2_ci'], out['mae_ci'] = [lo[0], hi[0]], [lo[1], hi[1]]
    return out


def ensemble(arm):
    """Best five checkpoints on 'select' (Category I count, then MAE). 'calib' fixes the cutoffs."""
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(path(arm, 'preds', 'cv*.npy')))
    preds = {n: np.load(path(arm, 'preds', n + '.npy')) for n in names}
    s = idx['select']
    score = {n: (-int((category(p[s], y[s]) == 'I').sum()), float(np.abs(p[s] - y[s]).mean())) for n, p in preds.items()}
    best = sorted(names, key=score.get)[:5]
    mean, std = np.mean([preds[n] for n in best], 0), np.std([preds[n] for n in best], 0)
    cut = float(np.median(std[idx['calib']]))
    terciles = np.quantile(std[idx['calib']], [1 / 3, 2 / 3]).tolist()
    tier = np.digitize(std, terciles)
    t = idx['test']
    info = {'members': best, 'select_scores': score, 'dispersion_cutoff_calib_median': cut,
            'dispersion_terciles_calib': terciles, 'category_range_from_training': RANGE,
            'test': metrics(mean, t),
            'test_by_dispersion_tier': {str(k): {'n': int((tier[t] == k).sum()),
                                                 'mae': float(np.abs(mean[t] - y[t])[tier[t] == k].mean()) if (tier[t] == k).any() else None}
                                        for k in range(3)},
            'per_checkpoint_test_mae': {n: float(np.abs(p[t] - y[t]).mean()) for n, p in preds.items()}}
    save_json(info, arm, 'ensemble.json')
    out = df[['id', 'SMILES', 'FFV', 'split', 'group']].assign(pred=mean, std=std, category=category(mean, y), tier=tier)
    out.to_csv(path(arm, 'predictions.csv'), index=False)
    print(f'[{arm}] test R2 {info["test"]["r2"]:.3f} MAE {info["test"]["mae"]:.5f}', flush=True)
    return best, mean, std, cut


def baselines():
    from sklearn.ensemble import GradientBoostingRegressor
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fps = [gen.GetFingerprint(m) for m in mols]
    x = np.zeros((len(df), 1024), np.int8)
    for row, fp in zip(x, fps):
        DataStructs.ConvertToNumpyArray(fp, row)
    tr, t = idx['train'], idx['test']
    sim = np.array([DataStructs.BulkTanimotoSimilarity(fp, [fps[j] for j in tr]) for fp in fps])
    gbm = GradientBoostingRegressor(n_estimators=10 if SMOKE else 500, max_depth=5, learning_rate=.05, random_state=42)
    preds = {'constant_train_median': np.full(len(df), np.median(y[tr])), 'nearest_neighbour': y[tr][sim.argmax(1)],
             'morgan_gbm': gbm.fit(x[tr], y[tr]).predict(x)}
    save_json({k: metrics(v, t) for k, v in preds.items()}, 'baselines', 'metrics.json')
    pd.DataFrame({'id': df.id, 'split': split, 'max_similarity_to_train': sim.max(1), **preds}).to_csv(
        path('baselines', 'predictions.csv'), index=False)
    print('[baselines] done', flush=True)


def chemprop():
    """Chemprop D-MPNN ensemble of five on the same split."""
    d = path('chemprop', 'x')[:-1]
    frame = df[df.split != 'calib'][['SMILES', 'FFV', 'split']].replace({'split': {'select': 'val'}})
    frame.to_csv(d + 'data.csv', index=False)
    df[['SMILES', 'FFV']].to_csv(d + 'all.csv', index=False)
    exe = shutil.which('chemprop')
    assert exe, 'chemprop is not installed'
    epochs = '4' if SMOKE else '100'
    subprocess.run([exe, 'train', '--data-path', d + 'data.csv', '--smiles-columns', 'SMILES', '--target-columns', 'FFV',
                    '--task-type', 'regression', '--splits-column', 'split', '--ensemble-size', '2' if SMOKE else '5',
                    '--epochs', epochs, '--data-seed', '42', '--pytorch-seed', '42', '--output-dir', d + 'model'], check=True)
    subprocess.run([exe, 'predict', '--test-path', d + 'all.csv', '--smiles-columns', 'SMILES',
                    '--model-paths', d + 'model', '--preds-path', d + 'preds.csv'], check=True)
    pred = pd.read_csv(d + 'preds.csv')['FFV'].to_numpy()
    save_json({'chemprop': metrics(pred, idx['test'])}, 'chemprop', 'metrics.json')
    print('[chemprop] done', flush=True)


# --------------------------------------------------------------------------- explanations
CF3 = Chem.MolFromSmarts('[CX4](F)(F)F')
MOTIF_SMARTS = {'spirobifluorene': 'C12(c3ccccc3-c3ccccc31)c1ccccc1-c1ccccc12',
                'triptycene': 'C12c3ccccc3C(c3ccccc31)c1ccccc12', 'CF3': '[CX4](F)(F)F'}


def xai(arm, graphs, members, hp, mean, std, cut):
    """Masking attributions for every molecule; matched random masks for test and motif molecules."""
    models = []
    for n in members:
        m = L.Model(hp, arm).to(DEVICE)
        m.load_state_dict(torch.load(path(arm, 'models', n + '.pt'), map_location=DEVICE))
        models.append(m)

    def deltas(pairs):
        """per-member (full - masked) for a list of (molecule index, atom list)."""
        full_cache = {}
        out = np.zeros((len(pairs), len(models)))
        for start in range(0, len(pairs), 20000):
            chunk = pairs[start:start + 20000]
            hidden = [L.masked(graphs[i], a) for i, a in chunk]
            need = sorted({i for i, _ in chunk})
            for k, m in enumerate(models):
                full_cache[k] = dict(zip(need, L.predict(m, [graphs[i] for i in need], DEVICE)))
                out[start:start + len(chunk), k] = [full_cache[k][i] for i, _ in chunk] - L.predict(m, hidden, DEVICE)
        return out

    frags = [(i, role, atoms) for i, mol in enumerate(mols) for role, atoms in L.fragment_masks(mol)]
    d = deltas([(i, a) for i, _, a in frags])
    rows = pd.DataFrame({'row': [i for i, _, _ in frags], 'role': [r for _, r, _ in frags],
                         'atoms': [' '.join(map(str, a)) for _, _, a in frags], 'size': [len(a) for _, _, a in frags],
                         'delta': d.mean(1), 'consistent': (d >= 0).all(1) | (d < 0).all(1)})
    rows['id'], rows['split'] = df.id.values[rows.row], split[rows.row]

    control = (split == 'test') | df[['spirobifluorene', 'triptycene']].any(axis=1).to_numpy()
    rng = np.random.default_rng(3)
    ctrl = [(k, i, m) for k, (i, _, a) in enumerate(frags) if control[i]
            for m in L.random_masks(mols[i], len(a), N_RANDOM, rng)]
    rd = np.abs(deltas([(i, m) for _, i, m in ctrl]).mean(1))
    by = pd.Series(rd).groupby([k for k, _, _ in ctrl])
    rows['random_percentile'] = np.nan
    for k, values in by:
        rows.loc[k, 'random_percentile'] = (values.to_numpy() < abs(rows.delta[k])).mean()
    rows.to_csv(path(arm, 'xai_fragments.csv'), index=False)

    # Scenario A-D: ensemble dispersion (cutoff from calib) x member agreement on the sign of fragment effects
    frac = rows.groupby('row').consistent.mean()
    sc = pd.DataFrame({'row': frac.index, 'consistent_fraction': frac.values})
    sc['low_dispersion'], sc['consistent'] = std[sc.row] <= cut, sc.consistent_fraction >= .5
    sc['scenario'] = np.select([sc.low_dispersion & sc.consistent, sc.low_dispersion, sc.consistent], ['A', 'B', 'C'], 'D')
    sc['id'], sc['split'], sc['abs_error'] = df.id.values[sc.row], split[sc.row], np.abs(mean - y)[sc.row]
    sc.to_csv(path(arm, 'scenarios.csv'), index=False)

    # motif attributions, split-resolved, counted by molecule and by independent scaffold group
    q = {k: Chem.MolFromSmarts(v) for k, v in MOTIF_SMARTS.items()}
    hits = [(i, name, sorted({a for match in mol.GetSubstructMatches(patt) for a in match}))
            for i, mol in enumerate(mols) for name, patt in q.items() if mol.HasSubstructMatch(patt)]
    md = deltas([(i, a) for i, _, a in hits])
    motif = pd.DataFrame({'id': [df.id[i] for i, _, _ in hits], 'motif': [n for _, n, _ in hits],
                          'split': [split[i] for i, _, _ in hits], 'group': [groups[i] for i, _, _ in hits],
                          'delta': md.mean(1), 'members_positive': (md > 0).sum(1)})
    motif.to_csv(path(arm, 'motif_attributions.csv'), index=False)
    fam = motif.groupby(['motif', 'split', 'group']).delta.agg(['mean', 'size']).reset_index()
    fam.groupby(['motif', 'split']).agg(scaffold_groups=('group', 'size'), molecules=('size', 'sum'),
                                        mean_of_group_means=('mean', 'mean'),
                                        groups_positive=('mean', lambda v: int((v > 0).sum()))).to_csv(
        path(arm, 'motif_summary.csv'))

    cf3_pairs(arm, mean, deltas)
    nylon_series(arm, mean, graphs, deltas)


def cf3_pairs(arm, mean, deltas):
    """Exact matched pairs: the partner differs from the CF3 molecule only by CF3 -> CH3 or H."""
    lookup = {Chem.MolToSmiles(m): i for i, m in enumerate(mols)}
    pairs = []
    for i, mol in enumerate(mols):
        matches = mol.GetSubstructMatches(CF3)
        if not matches:
            continue
        for new, repl in (('CH3', 'C'), ('H', '[H]')):
            r = Chem.MolFromSmiles(repl, sanitize=False)
            products = list(Chem.ReplaceSubstructs(mol, CF3, r)) + list(Chem.ReplaceSubstructs(mol, CF3, r, replaceAll=True))
            seen = set()
            for p in products:
                if Chem.SanitizeMol(p, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                    continue
                j = lookup.get(Chem.MolToSmiles(Chem.RemoveHs(p)))
                if j is None or j in seen:
                    continue
                seen.add(j)
                changed = len(matches) - len(mols[j].GetSubstructMatches(CF3))
                atoms = [a for m in matches for a in m] if changed == len(matches) else list(matches[0])
                pairs.append((i, j, new, changed, len(matches), atoms))
    cols = ['id_cf3', 'id_partner', 'replaced_by', 'n_replaced', 'split_cf3', 'split_partner', 'group',
            'observed_diff', 'predicted_diff', 'masking_delta']
    md = deltas([(p[0], p[5]) for p in pairs]).mean(1) if pairs else []
    out = pd.DataFrame([[df.id[i], df.id[j], new, changed, split[i], split[j], groups[i], float(y[i] - y[j]),
                         float(mean[i] - mean[j]), m] for (i, j, new, changed, _, _), m in zip(pairs, md)], columns=cols)
    out.to_csv(path(arm, 'cf3_pairs.csv'), index=False)
    summary = {}
    for name, sub in (('all', out), ('both_test', out[(out.split_cf3 == 'test') & (out.split_partner == 'test')])):
        if len(sub):
            summary[name] = {'pairs': len(sub), 'scaffold_groups': int(sub.group.nunique()),
                             'observed_positive': int((sub.observed_diff > 0).sum()),
                             'prediction_sign_agrees': int((np.sign(sub.predicted_diff) == np.sign(sub.observed_diff)).sum()),
                             'masking_sign_agrees': int((np.sign(sub.masking_delta) == np.sign(sub.observed_diff)).sum())}
    save_json(summary, arm, 'cf3_summary.json')


def nylon_series(arm, mean, graphs, deltas):
    """Held-out nylons: prediction against spacer length, and the mean effect of masking one CH2."""
    rows = []
    ch2 = Chem.MolFromSmarts('[CH2X4]')
    ids = [i for i in np.where(df.nylon)[0]]
    if len(ids) < 3:
        return
    pairs = [(i, [a[0]]) for i in ids for a in mols[i].GetSubstructMatches(ch2)]
    d = pd.Series(deltas(pairs).mean(1)).groupby([i for i, _ in pairs]).mean()
    for i in ids:
        n_c = sum(a.GetSymbol() == 'C' for a in mols[i].GetAtoms()) - 2
        rows.append((df.id[i], n_c, float(y[i]), float(mean[i]), float(d.get(i, np.nan))))
    out = pd.DataFrame(rows, columns=['id', 'spacer_carbons', 'ffv', 'predicted', 'mean_delta_per_CH2'])
    out.to_csv(path(arm, 'nylon_series.csv'), index=False)
    rng = np.random.default_rng(5)
    res = {'n_polymers': len(out)}
    for col in ['ffv', 'predicted', 'mean_delta_per_CH2']:
        rho = stats.spearmanr(out.spacer_carbons, out[col]).statistic
        null = [stats.spearmanr(rng.permutation(out.spacer_carbons.values), out[col]).statistic for _ in range(10000)]
        res[col] = {'spearman': rho, 'permutation_p': (1 + np.sum(np.abs(null) >= abs(rho))) / 10001}
    save_json(res, arm, 'nylon_stats.json')


def main():
    import rdkit
    import torch_geometric
    save_json({**{k: manifest[k] for k in ('split_sha256', 'source_sha256', 'seed')},
               'code_sha256': {f: sha(os.path.join(HERE, f)) for f in ('ffv_lib.py', 'pipeline.py')},
               'torch': torch.__version__, 'torch_geometric': torch_geometric.__version__,
               'rdkit': rdkit.__version__, 'device': torch.cuda.get_device_name() if DEVICE == 'cuda' else 'cpu',
               'arms': ARMS, 'smoke': SMOKE}, 'manifest.json')
    print('device', DEVICE, '| molecules', len(df), '|', {k: len(v) for k, v in idx.items()}, flush=True)
    failed = []
    try:
        for arm in ARMS:   # the primary arm (explicit) finishes completely before the ablations start
            graphs = [L.graph(s, arm) for s in df.SMILES]
            hp = hpo(arm, graphs)
            cross_validate(arm, graphs, hp)
            members, mean, std, cut = ensemble(arm)
            if not os.path.exists(path(arm, 'cf3_summary.json')):
                timed('xai', lambda: xai(arm, graphs, members, hp, mean, std, cut))
                print(f'[{arm}] explanations done', flush=True)
        if not os.path.exists(path('baselines', 'metrics.json')):
            timed('baselines', baselines)
        if not os.path.exists(path('chemprop', 'metrics.json')):
            try:
                timed('chemprop', chemprop)
            except OutOfTime:
                raise
            except Exception as e:
                failed.append(f'chemprop: {e!r}')
    except OutOfTime as e:
        print(f'\nSTOPPED for time before a "{e}" step. Run again with PREV set to this output.', flush=True)
        return
    print('\nFAILED steps:' if failed else '\nALL STEPS COMPLETE', *failed, flush=True)


if __name__ == '__main__':
    main()
