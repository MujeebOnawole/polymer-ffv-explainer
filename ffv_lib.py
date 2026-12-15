"""Graphs, model, masks and training. Matches build_data.py (node features, bond relations)
and model.py (RGCN + weighted-sum readout + three dense layers + sigmoid FFV head)."""
import random

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import RGCNConv, global_add_pool

ARMS = ('explicit', 'collapsed', 'deleted', 'edge_only')
SYMBOLS = ['B', 'C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'As', 'Se', 'Br', 'Te', 'I', 'At', '*', 'other']
HYBRID = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP3,
          Chem.rdchem.HybridizationType.SP3D, Chem.rdchem.HybridizationType.SP3D2, 'other']
AROMATIC_COLUMN = 32
N_FEATURES = 41


def one_hot(x, allowed, unknown_last=True):
    if x not in allowed:
        if not unknown_last:
            raise ValueError(f'{x} not in {allowed}')
        x = allowed[-1]
    return [x == a for a in allowed]


def mol_from(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f'invalid SMILES: {smiles}')
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    return mol


def atom_features(a):
    f = (one_hot(a.GetSymbol(), SYMBOLS) + one_hot(a.GetDegree(), list(range(7)), False)
         + [a.GetFormalCharge(), a.GetNumRadicalElectrons()] + one_hot(a.GetHybridization(), HYBRID)
         + [a.GetIsAromatic()] + one_hot(a.GetTotalNumHs(), list(range(5))))
    cip = a.GetProp('_CIPCode') if a.HasProp('_CIPCode') else None
    f += (one_hot(cip, ['R', 'S']) if cip else [False, False]) + [a.HasProp('_ChiralityPossible')]
    return np.array(f, dtype=np.float32)


def graph(smiles, arm):
    """explicit: aromatic bonds are a 4th relation; collapsed: folded into SINGLE;
    deleted: removed from message passing; edge_only: explicit, aromatic node flag zeroed."""
    mol = mol_from(smiles)
    x = np.stack([atom_features(a) for a in mol.GetAtoms()])
    assert x.shape[1] == N_FEATURES
    if arm == 'edge_only':
        x[:, AROMATIC_COLUMN] = 0
    rel = {Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1, Chem.BondType.TRIPLE: 2,
           Chem.BondType.AROMATIC: {'explicit': 3, 'edge_only': 3, 'collapsed': 0, 'deleted': -1}[arm]}
    src, dst, et = [], [], []
    for b in mol.GetBonds():
        u, v, t = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), rel.get(b.GetBondType(), 0)
        if t >= 0:
            src += [u, v]
            dst += [v, u]
            et += [t, t]
    return Data(x=torch.from_numpy(x), edge_index=torch.tensor([src, dst], dtype=torch.long).reshape(2, -1),
                edge_type=torch.tensor(et, dtype=torch.long), smask=torch.ones(len(x)))


def masked(g, atoms):
    smask = torch.ones(g.num_nodes)
    smask[list(atoms)] = 0
    return Data(x=g.x, edge_index=g.edge_index, edge_type=g.edge_type, smask=smask)


class Model(nn.Module):
    def __init__(self, hp, arm):
        super().__init__()
        rel = 4 if arm in ('explicit', 'edge_only') else 3
        self.convs, self.res, self.bns = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        n = N_FEATURES
        for h in hp['hidden']:
            self.convs.append(RGCNConv(n, h, rel))
            self.res.append(nn.Linear(n, h))
            self.bns.append(nn.BatchNorm1d(h))
            n = h
        self.drop = nn.Dropout(hp['rgcn_dropout'])
        self.weight = nn.Sequential(nn.Linear(n, 1), nn.Sigmoid())
        layers = []
        for _ in range(3):
            layers += [nn.Dropout(hp['ffn_dropout']), nn.Linear(n, hp['ffn']), nn.ReLU(), nn.BatchNorm1d(hp['ffn'])]
            n = hp['ffn']
        self.ffn = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(n, 1), nn.Sigmoid())

    def forward(self, g):
        keep = g.smask.unsqueeze(-1)
        x = g.x * keep
        for conv, res, bn in zip(self.convs, self.res, self.bns):
            x = self.drop(torch.relu(bn(conv(x, g.edge_index, g.edge_type) + res(x))))
        pooled = global_add_pool(x * self.weight(x) * keep, g.batch)
        return self.head(self.ffn(pooled)).squeeze(-1)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, graphs, device, batch=512):
    model.eval()
    return np.concatenate([model(b.to(device)).cpu().numpy() for b in DataLoader(graphs, batch_size=batch)])


def train(hp, arm, graphs, y, train_idx, val_idx, device, max_epochs, patience, seed=42):
    """MAE loss, Adam, plateau scheduler, early stopping on the held-out fold."""
    seed_all(seed)
    for g, v in zip(graphs, y):
        g.y = torch.tensor([v], dtype=torch.float)
    model = Model(hp, arm).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    loader = DataLoader([graphs[i] for i in train_idx], batch_size=128, shuffle=True, drop_last=True)
    val = [graphs[i] for i in val_idx]
    best, state, best_epoch = np.inf, None, 0
    for epoch in range(max_epochs):
        model.train()
        for b in loader:
            b = b.to(device)
            loss = torch.abs(model(b) - b.y).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        mae = float(np.abs(predict(model, val, device) - y[val_idx]).mean())
        sched.step(mae)
        if mae < best:
            best, best_epoch = mae, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    return model, best, best_epoch


def fragment_masks(mol, topk=6):
    """Backbone, fused ring systems, linkers, end groups and side chains, then a greedy
    non-overlapping selection by size (same decomposition as predict.py)."""
    n = mol.GetNumAtoms()
    nbrs = {a.GetIdx(): [b.GetIdx() for b in a.GetNeighbors()] for a in mol.GetAtoms()}
    stars = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    backbone = list(Chem.GetShortestPath(mol, stars[0], stars[1]))
    found = [('backbone', sorted(backbone))]
    fused = []
    for ring in mol.GetRingInfo().AtomRings():
        s = set(ring)
        for f in [f for f in fused if f & s]:
            s |= f
            fused.remove(f)
        fused.append(s)
    found += [('ring_system', sorted(s)) for s in sorted(fused, key=len, reverse=True)[:2]]
    in_ring = set().union(*fused) if fused else set()
    linkers = []
    for a in range(n):
        if a not in in_ring and sum(b in in_ring for b in nbrs[a]) >= 2:
            local = {a}
            for b in nbrs[a]:
                local |= {b, *nbrs[b]}
            if sorted(local) not in linkers:
                linkers.append(sorted(local))
    found += [('linker', x) for x in sorted(linkers, key=len, reverse=True)[:2]]
    for s in stars:
        local = {s}
        for b in nbrs[s]:
            local |= {b, *nbrs[b]}
        found.append(('end_group', sorted(local)))
    seen, comps = set(backbone), []
    for a in range(n):
        if a in seen:
            continue
        stack, comp = [a], set()
        while stack:
            u = stack.pop()
            if u not in seen:
                seen.add(u)
                comp.add(u)
                stack += nbrs[u]
        comps.append(sorted(comp))
    found += [('side_chain', c) for c in sorted(comps, key=len, reverse=True)[:2]]
    used, chosen = set(), []
    for role, atoms in sorted(found, key=lambda r: (-len(r[1]), r[0])):
        if used.isdisjoint(atoms) and len(atoms) < n:
            chosen.append((role, atoms))
            used |= set(atoms)
            if len(chosen) == topk:
                break
    return chosen


def random_masks(mol, size, n, rng):
    """Random connected atom sets of the same size as a fragment ('*' atoms excluded)."""
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 0]
    nbrs = {i: [b.GetIdx() for b in mol.GetAtomWithIdx(i).GetNeighbors() if b.GetAtomicNum() != 0] for i in heavy}
    out = []
    for _ in range(n):
        chosen = {int(rng.choice(heavy))}
        while len(chosen) < min(size, len(heavy)):
            frontier = sorted({b for a in chosen for b in nbrs[a]} - chosen)
            if not frontier:
                break
            chosen.add(int(rng.choice(frontier)))
        out.append(sorted(chosen))
    return out
