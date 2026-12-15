"""Motif masks against size-matched random connected masks (run on CPU from the checkpoints in ffv_out/).
Also scores single-atom masking on the held-out nylons. Run after run_training.py."""
import json, os, sys
import numpy as np, pandas as pd, torch
from rdkit import Chem

kg = os.path.dirname(os.path.abspath(__file__))
os.environ.update(DATA=kg + '/data', OUT=kg + '/ffv_out')
sys.path.insert(0, kg)
import ffv_lib as L
import pipeline as P

out, raw, atomrows = [], [], []
for arm in L.ARMS:
    members = P.load_json(arm, 'ensemble.json')['members']
    trials = P.load_json(arm, 'hpo.json')
    hp = min(trials, key=lambda r: r['val_mae'])['hp']
    models = []
    for n in members:
        m = L.Model(hp, arm)
        m.load_state_dict(torch.load(P.path(arm, 'models', n + '.pt'), map_location='cpu'))
        models.append(m.eval())
    stored = pd.read_csv(P.path(arm, 'motif_attributions.csv'))
    rng = np.random.default_rng(3)
    for name in ('spirobifluorene', 'triptycene'):
        patt = Chem.MolFromSmarts(P.MOTIF_SMARTS[name])
        for i, mol in enumerate(P.mols):
            if not mol.HasSubstructMatch(patt):
                continue
            atoms = sorted({a for match in mol.GetSubstructMatches(patt) for a in match})
            masks = [atoms] + L.random_masks(mol, len(atoms), 200, rng)
            g = L.graph(P.df.SMILES[i], arm)
            graphs = [g] + [L.masked(g, a) for a in masks]
            pred = np.mean([L.predict(m, graphs, 'cpu') for m in models], 0)
            d = pred[0] - pred[1:]
            old = stored[(stored.id == P.df.id[i]) & (stored.motif == name)].delta.iloc[0]
            assert abs(old - d[0]) < 1e-4, (old, d[0])
            r = d[1:]
            raw += [(arm, name, P.df.id[i], k, v) for k, v in enumerate(r)]
            # a random mask can coincide with the motif when the molecule is little more than the motif
            distinct = np.array([len(set(a) & set(atoms)) / len(atoms) for a in masks[1:]])
            out.append({'arm': arm, 'motif': name, 'id': P.df.id[i], 'split': P.split[i], 'motif_atoms': len(atoms),
                        'heavy_atoms': mol.GetNumHeavyAtoms(), 'overlap': distinct.mean(), 'motif_delta': d[0],
                        'random_mean': r.mean(), 'random_frac_positive': (r > 0).mean(),
                        'percentile_signed': (r < d[0]).mean()})
    # single-atom masking on every held-out nylon (one mask per heavy atom)
    ch2 = Chem.MolFromSmarts('[CH2X4]')
    for i in np.where(P.df.nylon)[0]:
        mol, g = P.mols[i], L.graph(P.df.SMILES[i], arm)
        atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()]
        pred = np.mean([L.predict(m, [g] + [L.masked(g, [a]) for a in atoms], 'cpu') for m in models], 0)
        isch2 = {m[0] for m in mol.GetSubstructMatches(ch2)}
        for a, d in zip(atoms, pred[0] - pred[1:]):
            el = mol.GetAtomWithIdx(a).GetSymbol()
            atomrows.append((arm, P.df.id[i], 'CH2' if a in isch2 else {'C': 'carbonyl C'}.get(el, el), d))
    print(arm, 'done', flush=True)
t = pd.DataFrame(out)
pd.DataFrame(raw, columns=['arm', 'motif', 'id', 'draw', 'random_delta']).to_csv(kg + '/results/motif_random_draws.csv', index=False)
pd.DataFrame(atomrows, columns=['arm', 'id', 'atom', 'delta']).to_csv(kg + '/results/nylon_single_atom.csv', index=False)
t.to_csv(kg + '/results/motif_random_control.csv', index=False)
print(t.groupby(['arm', 'motif', 'split'])[['motif_delta', 'random_mean', 'random_frac_positive', 'percentile_signed', 'overlap']].mean().round(4).to_string())
print(t[(t.arm == 'explicit') & (t.split == 'test')].round(4).to_string(index=False))
