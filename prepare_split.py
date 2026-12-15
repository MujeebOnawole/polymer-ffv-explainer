"""Freeze the FFV data set and split. Run once, locally, from the repository root:
    python prepare_split.py

Rules (fixed before any model is trained):
- molecules without exactly two '*' are excluded;
- the grouping unit is the Murcko scaffold; acyclic repeat units are grouped by Butina clustering;
- groups that contain duplicates (same repeat unit, stereo ignored) are merged;
- nylon series (linear aliphatic diamides) are held out as a whole in test;
- for spirobifluorene and triptycene the largest scaffold stays in training, all others go to test;
- remaining groups are assigned at random (seed 42): train 65 / select 10 / calib 10 / test 15.
'select' picks the ensemble, 'calib' sets the dispersion cutoffs; neither trains any model.
"""
import hashlib
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog('rdApp.*')
SEED = 42
OUT = 'data'
TARGET = {'train': .65, 'select': .10, 'calib': .10, 'test': .15}
NYLON = re.compile(r'^\*C{2,}NC\(=O\)C{2,}C\(=O\)N\*$')
MOTIFS = {'spirobifluorene': 'C12(c3ccccc3-c3ccccc31)c1ccccc1-c1ccccc12',
          'triptycene': 'C12c3ccccc3C(c3ccccc31)c1ccccc12'}


def ring_key(mol):
    """Identical for shifted cut points: join the two ends of the repeat unit."""
    s = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    n0, n1 = (a.GetNeighbors()[0].GetIdx() for a in s)
    if n0 == n1 or mol.GetBondBetweenAtoms(n0, n1) is not None:
        return None
    rw = Chem.RWMol(mol)
    rw.AddBond(n0, n1, Chem.BondType.SINGLE)
    for i in sorted((a.GetIdx() for a in s), reverse=True):
        rw.RemoveAtom(i)
    m = rw.GetMol()
    if Chem.SanitizeMol(m, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
        return None
    return Chem.MolToSmiles(m, isomericSmiles=False)


raw = pd.read_csv('data/ffv_data.csv')
df = raw[raw.FFV.notna()][['id', 'SMILES', 'FFV']].reset_index(drop=True)
mols = [Chem.MolFromSmiles(s) for s in df.SMILES]
assert all(m is not None for m in mols)
n_star = np.array([sum(a.GetAtomicNum() == 0 for a in m.GetAtoms()) for m in mols])
ok = (n_star == 2) & np.array([all(a.GetDegree() == 1 for a in m.GetAtoms() if a.GetAtomicNum() == 0) for m in mols])
excluded = df.id[~ok].tolist()
df, mols = df[ok].reset_index(drop=True), [m for m, k in zip(mols, ok) if k]

df['nylon'] = [bool(NYLON.match(s)) for s in df.SMILES]
for name, sma in MOTIFS.items():
    q = Chem.MolFromSmarts(sma)
    df[name] = [m.HasSubstructMatch(q) for m in mols]

scaffold = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
acyclic = [i for i, s in enumerate(scaffold) if not s and not df.nylon[i]]
fps = [gen.GetFingerprint(mols[i]) for i in acyclic]
dists = []
for i in range(1, len(fps)):
    dists.extend(1 - x for x in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
group = list(scaffold)
for k, cluster in enumerate(Butina.ClusterData(dists, len(fps), 0.5, isDistData=True)):
    for j in cluster:
        group[acyclic[j]] = f'acyclic_{k}'
for i in np.where(df.nylon)[0]:
    group[i] = 'nylon_series'

# merge groups that share a duplicate
parent = {g: g for g in group}


def find(g):
    while parent[g] != g:
        parent[g] = parent[parent[g]]
        g = parent[g]
    return g


for keys in ([Chem.MolToSmiles(m, isomericSmiles=False) for m in mols], [ring_key(m) for m in mols]):
    first = {}
    for g, k in zip(group, keys):
        if k is None:
            continue
        a, b = find(first.setdefault(k, g)), find(g)
        if a != b:
            parent[b] = a
df['group'] = [find(g) for g in group]

members = defaultdict(list)
for i, g in enumerate(df.group):
    members[g].append(i)
assigned = {}
for g, idx in members.items():
    if df.nylon.iloc[idx].any():
        assigned[g] = 'test'
for name in MOTIFS:
    groups = sorted({df.group[i] for i in np.where(df[name])[0]}, key=lambda g: (-df[name].iloc[members[g]].sum(), g))
    for k, g in enumerate(groups):
        assigned.setdefault(g, 'train' if k == 0 else 'test')

rng = np.random.default_rng(SEED)
n = len(df)
count = {s: sum(len(members[g]) for g, v in assigned.items() if v == s) for s in TARGET}
free = sorted(g for g in members if g not in assigned)
rng.shuffle(free)
for g in free:
    if len(members[g]) > 0.02 * n:
        split = 'train'
    else:  # the split that is furthest below its target
        split = max(TARGET, key=lambda s: TARGET[s] - count[s] / n)
    assigned[g] = split
    count[split] += len(members[g])
df['split'] = df.group.map(assigned)

assert df.groupby('group').split.nunique().max() == 1
assert (df.split[df.nylon] == 'test').all()

import os
os.makedirs(OUT, exist_ok=True)
df[['id', 'SMILES', 'FFV', 'split', 'group', 'nylon', *MOTIFS]].to_csv(f'{OUT}/ffv_split.csv', index=False)
digest = hashlib.sha256(open(f'{OUT}/ffv_split.csv', 'rb').read()).hexdigest()
report = {'seed': SEED, 'n': n, 'excluded_ids_not_two_star': excluded, 'split_sha256': digest,
          'source_sha256': hashlib.sha256(open('data/ffv_data.csv', 'rb').read()).hexdigest(),
          'counts': df.split.value_counts().to_dict(), 'n_groups': df.group.nunique(),
          'acyclic_by_split': df.split[[not s for s in scaffold]].value_counts().to_dict(),
          'nylon_n': int(df.nylon.sum()),
          'motifs': {m: {s: {'molecules': int(((df.split == s) & df[m]).sum()),
                             'scaffolds': int(df.group[(df.split == s) & df[m]].nunique())} for s in TARGET}
                     for m in MOTIFS},
          'ffv_mean_by_split': df.groupby('split').FFV.mean().round(4).to_dict()}
json.dump(report, open(f'{OUT}/split_manifest.json', 'w'), indent=2)
print(json.dumps({k: v for k, v in report.items() if k != 'excluded_ids_not_two_star'}, indent=2))
print('excluded:', len(excluded))
