"""Figures 2 to 6, S1 and S2, drawn from data/ and results/ into figures/."""
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

HERE = Path(__file__).resolve().parent
ROOT, HERE = HERE, HERE / 'figures'
HERE.mkdir(exist_ok=True)
R, O = ROOT / 'results', ROOT / 'results' / 'ffv_out'
BLUE, ORANGE, GREEN, PINK, GREY, BLACK = '#0072B2', '#E69F00', '#009E73', '#CC79A7', '#777777', '#000000'
ARMS = ['explicit', 'collapsed', 'deleted', 'edge_only']
NAME = {'explicit': 'Explicit', 'collapsed': 'Collapsed', 'deleted': 'Deleted', 'edge_only': 'Edge-only',
        'chemprop': 'Chemprop', 'morgan_gbm': 'Morgan boosting', 'nearest_neighbour': 'Nearest neighbour'}
plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .8, 'legend.frameon': False})
load = lambda *p: json.load(open(O.joinpath(*p)))
split = pd.read_csv(ROOT / 'data' / 'ffv_split.csv')


def save(fig, name):
    fig.savefig(HERE / f'{name}.png', dpi=600, bbox_inches='tight')
    fig.savefig(HERE / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


def panel(ax, letter, dx=-.14):
    ax.text(dx, 1.04, f'({letter})', transform=ax.transAxes, fontweight='bold', fontsize=10)


# Figure 2: accuracy with intervals
m = {a: load(a, 'ensemble.json')['test'] for a in ARMS}
m['chemprop'] = load('chemprop', 'metrics.json')['chemprop']
base = load('baselines', 'metrics.json')
m.update({k: base[k] for k in ('morgan_gbm', 'nearest_neighbour')})
order = ['explicit', 'collapsed', 'deleted', 'edge_only', 'chemprop', 'morgan_gbm', 'nearest_neighbour']
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, key, ci, label, scale, fmt in ((axes[0], 'r2', 'r2_ci', 'Test R²', 1, '{:.3f}'),
                                       (axes[1], 'mae', 'mae_ci', 'Test MAE (×10⁻³ FFV units)', 1000, '{:.2f}')):
    for i, k in enumerate(order):
        v, (lo, hi) = m[k][key] * scale, np.array(m[k][ci]) * scale
        colour = BLUE if k in ARMS else (ORANGE if k == 'chemprop' else GREY)
        ax.plot([lo, hi], [i, i], color=colour, lw=1.6)
        ax.plot(v, i, 'o', color=colour, ms=5)
        ax.text(v, i - .22, fmt.format(v), ha='center', va='bottom', fontsize=8)
    ax.set_xlabel(label)
    ax.set_yticks(range(len(order)), [NAME[k] for k in order])
    ax.set_ylim(len(order) - .5, -.8)
panel(axes[0], 'a', -.38)
panel(axes[1], 'b', -.06)
fig.tight_layout(w_pad=1.5)
save(fig, 'Figure2_accuracy')

# Figure 3: reliability
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'width_ratios': [1, 1.15]})
colours = dict(zip(ARMS, (BLUE, ORANGE, GREEN, PINK)))
for k, a in enumerate(ARMS):
    t = load(a, 'ensemble.json')['test_by_dispersion_tier']
    y = [t[str(i)]['mae'] * 1000 for i in range(3)]
    axes[0].plot(range(3), y, marker='osD^'[k], color=colours[a], label=NAME[a], lw=1.2, ms=5)
    if a == 'explicit':
        for i, v in enumerate(y):
            axes[0].annotate(f'{v:.1f}', (i, v), textcoords='offset points', xytext=(0, -16) if i < 2 else (-18, 0), ha='center', fontsize=8)
axes[0].set_xticks(range(3), ['Low', 'Middle', 'High'])
axes[0].set_xlabel('Ensemble dispersion tercile')
axes[0].set_ylabel('Test MAE (×10⁻³ FFV units)')
axes[0].set_ylim(0, 12)
axes[0].legend(fontsize=8, loc='upper left')
sc = pd.read_csv(O / 'explicit' / 'scenarios.csv')
sc = sc[sc.split == 'test'].merge(split[['id', 'group']], on='id')
rng = np.random.default_rng(0)
for i, s in enumerate('ABCD'):
    sub = sc[sc.scenario == s]
    by = [g.abs_error.to_numpy() for _, g in sub.groupby('group')]
    boot = [np.concatenate([by[j] for j in rng.integers(len(by), size=len(by))]).mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5]) * 1000
    v = sub.abs_error.mean() * 1000
    axes[1].bar(i, v, color=BLUE if s in 'AB' else GREY, width=.65)
    axes[1].errorbar(i, v, [[v - lo], [hi - v]], color=BLACK, capsize=3, lw=1)
    axes[1].text(i, hi + .3, f'{v:.1f}\nn = {len(sub)}', ha='center', va='bottom', fontsize=8)
axes[1].set_xticks(range(4), ['A', 'B', 'C', 'D'])
axes[1].set_xlabel('Scenario (explicit representation)')
axes[1].set_ylabel('Test MAE (×10⁻³ FFV units)')
axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.18)
panel(axes[0], 'a')
panel(axes[1], 'b')
fig.tight_layout(w_pad=2.5)
save(fig, 'Figure3_reliability')


def structure(smiles, smarts, w=900, h=620):
    rdDepictor.SetPreferCoordGen(True)
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    hit = sorted({a for t in mol.GetSubstructMatches(Chem.MolFromSmarts(smarts)) for a in t})
    bonds = [b.GetIdx() for b in mol.GetBonds() if b.GetBeginAtomIdx() in hit and b.GetEndAtomIdx() in hit]
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions()
    o.useBWAtomPalette()
    o.addStereoAnnotation = False
    o.bondLineWidth = 3
    o.setHighlightColour((0.34, 0.71, 0.91))
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=hit, highlightBonds=bonds)
    d.FinishDrawing()
    return Image.open(io.BytesIO(d.GetDrawingText()))


# Figure 6: motif masks against size-matched random masks (explicit, held-out molecules)
t = pd.read_csv(R / 'motif_random_control.csv')
t = t[(t.arm == 'explicit') & (t.split == 'test')].sort_values(['motif', 'motif_delta'])
draws = pd.read_csv(R / 'motif_random_draws.csv')
draws = draws[draws.arm == 'explicit']
SMARTS = {'spirobifluorene': 'C12(c3ccccc3-c3ccccc31)c1ccccc1-c1ccccc12',
          'triptycene': 'C12c3ccccc3C(c3ccccc31)c1ccccc12'}
fig = plt.figure(figsize=(7.2, 5.4))
gs = fig.add_gridspec(2, 2, height_ratios=[.9, 1.2])
for k, motif in enumerate(SMARTS):
    ax = fig.add_subplot(gs[0, k])
    row = t[t.motif == motif].iloc[-1]
    ax.imshow(structure(split[split.id == row.id].SMILES.iloc[0], SMARTS[motif]))
    ax.axis('off')
    ax.text(.5, -.04, f'{motif.capitalize()}, ΔF = +{row.motif_delta:.3f}', transform=ax.transAxes,
            ha='center', va='top', fontsize=9)
    panel(ax, 'ab'[k], 0)
ax = fig.add_subplot(gs[1, :])
for i, row in enumerate(t.itertuples()):
    r = draws[(draws.motif == row.motif) & (draws.id == row.id)].random_delta.to_numpy()
    v = ax.violinplot(r, positions=[i], widths=.75, showextrema=False)
    v['bodies'][0].set_facecolor(GREY)
    v['bodies'][0].set_alpha(.45)
    ax.plot([i - .2, i + .2], [np.median(r)] * 2, color=BLACK, lw=1)
    ax.plot(i, row.motif_delta, 'D', color=BLUE, ms=7)
    ax.text(i, max(r.max(), row.motif_delta) + .005, f'{100 * row.percentile_signed:.0f}', ha='center', fontsize=8)
labels = [f'{"Spiro" if r.motif == "spirobifluorene" else "Trip"} {j}' for r, j in
          zip(t.itertuples(), list(range(1, 4)) + list(range(1, 5)))]
ax.set_xticks(range(len(t)), labels)
ax.axhline(0, color=BLACK, lw=.6, ls=':')
ax.set_ylabel('ΔF (FFV units)')
ax.set_ylim(min(-.01, draws.random_delta.min()) - .028, .072)
ax.plot([], [], 'D', color=BLUE, label='Motif mask')
ax.fill_between([], [], color=GREY, alpha=.45, label='200 random masks of equal size (line, median)')
ax.legend(loc='lower left', fontsize=8, ncol=2)
panel(ax, 'c', -.08)
fig.tight_layout(h_pad=2)
save(fig, 'Figure6_motif_control')

# Figure 4: held-out nylons
n = pd.read_csv(O / 'explicit' / 'nylon_series.csv')
a = pd.read_csv(R / 'nylon_single_atom.csv')
a = a[a.arm == 'explicit']
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
ax = axes[0]
ax.plot(n.spacer_carbons, n.ffv, 'o', color=GREY, mfc='none', ms=5, label='Dataset FFV')
ax.plot(n.spacer_carbons, n.predicted, 'x', color=BLUE, ms=5, label='Predicted')
rho = load('explicit', 'nylon_stats.json')['predicted']['spearman']
ax.text(.97, .05, f'n = {len(n)}\nSpearman ρ (predicted) = {rho:.3f}', transform=ax.transAxes, ha='right', fontsize=8)
ax.set_xlabel('Methylene spacer length (carbon atoms)')
ax.set_ylabel('FFV')
ax.legend(fontsize=8, loc='upper left')
ax = axes[1]
kinds = ['CH2', 'carbonyl C', 'N', 'O']
for i, k in enumerate(kinds):
    v = a[a.atom == k].delta.to_numpy() * 1000
    ax.plot(i + np.random.default_rng(i).uniform(-.22, .22, len(v)), v, '.', color=BLUE if k == 'CH2' else ORANGE, ms=3, alpha=.6)
    ax.text(i, max(v.max(), 0) + .9, f'{100 * (v > 0).mean():.0f}% > 0\nn = {len(v)}', ha='center', fontsize=8)
ax.axhline(0, color=BLACK, lw=.8)
ax.set_xticks(range(4), ['CH₂ carbon', 'Carbonyl C', 'N', 'O'])
ax.set_xlabel('Masked atom')
ax.set_ylabel('Single-atom ΔF (×10⁻³ FFV units)')
ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] + 4)
panel(axes[0], 'a')
panel(axes[1], 'b')
fig.tight_layout(w_pad=2.5)
save(fig, 'Figure4_nylon')

# Figure 5: exact CF3 matched pairs
c = pd.read_csv(O / 'explicit' / 'cf3_pairs.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharex=True, sharey=True)
lim = float(np.abs(c[['observed_diff', 'predicted_diff', 'masking_delta']].to_numpy()).max()) * 1.05
for ax, col, label in ((axes[0], 'predicted_diff', 'Predicted pair difference'),
                       (axes[1], 'masking_delta', 'CF₃ masking ΔF')):
    ax.axhline(0, color=BLACK, lw=.6)
    ax.axvline(0, color=BLACK, lw=.6)
    ax.plot([-lim, lim], [-lim, lim], ls=':', color=GREY, lw=.8)
    lines = []
    for repl, colour, marker, lab in (('CH3', BLUE, 'o', 'CF₃ vs CH₃'), ('H', ORANGE, '^', 'CF₃ vs H')):
        s = c[c.replaced_by == repl]
        ax.plot(s.observed_diff, s[col], marker, color=colour, ms=4, alpha=.75, label=lab)
        ok = int((np.sign(s[col]) == np.sign(s.observed_diff)).sum())
        rho = s[[col, 'observed_diff']].corr('spearman').iloc[0, 1]
        lines.append(f'{lab.split()[-1]} pairs, sign {ok}/{len(s)}, ρ = {rho:.2f}')
    ax.text(.02, .98, '\n'.join(lines), transform=ax.transAxes, va='top', fontsize=8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel('Observed FFV difference')
    ax.set_ylabel(label)
    ax.tick_params(labelleft=True)
axes[0].legend(loc='lower right', fontsize=8)
panel(axes[0], 'a')
panel(axes[1], 'b')
fig.tight_layout(w_pad=2)
save(fig, 'Figure5_CF3_pairs')

# Figure S1: parity and residuals
p = pd.read_csv(O / 'explicit' / 'predictions.csv')
p = p[p.split == 'test']
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
axes[0].plot(p.FFV, p.pred, '.', color=BLUE, ms=3, alpha=.5)
lo, hi = min(p.FFV.min(), p.pred.min()), max(p.FFV.max(), p.pred.max())
axes[0].plot([lo, hi], [lo, hi], ls=':', color=BLACK, lw=.8)
axes[0].set_xlabel('Dataset FFV')
axes[0].set_ylabel('Predicted FFV')
axes[0].text(.03, .97, f'n = {len(p)}\nR² = {m["explicit"]["r2"]:.3f}\nMAE = {m["explicit"]["mae"]:.4f}',
             transform=axes[0].transAxes, va='top', fontsize=8)
axes[1].plot(p.pred, p.pred - p.FFV, '.', color=BLUE, ms=3, alpha=.5)
axes[1].axhline(0, color=BLACK, lw=.8)
axes[1].set_xlabel('Predicted FFV')
axes[1].set_ylabel('Predicted minus dataset FFV')
panel(axes[0], 'a', -.2)
panel(axes[1], 'b', -.2)
fig.tight_layout(w_pad=2.5)
save(fig, 'FigureS1_parity')
# Figure S2: five nylons spanning the spacer-length range, labelled with the count used in Figure 4
pick = n.sort_values('spacer_carbons').drop_duplicates('spacer_carbons').reset_index(drop=True)
pick = pick.iloc[np.linspace(0, len(pick) - 1, 5).round().astype(int)]
fig, axes = plt.subplots(5, 1, figsize=(7.2, 5.2))
for ax, r in zip(axes, pick.itertuples()):
    d = rdMolDraw2D.MolDraw2DCairo(2400, 300)
    d.drawOptions().useBWAtomPalette()
    d.drawOptions().bondLineWidth = 4
    mol = Chem.MolFromSmiles(split[split.id == r.id].SMILES.iloc[0])
    rdDepictor.SetPreferCoordGen(True)
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    ax.imshow(Image.open(io.BytesIO(d.GetDrawingText())))
    ax.axis('off')
    ax.set_title(f'{r.spacer_carbons} methylene carbons, FFV {r.ffv:.3f}', fontsize=9, loc='left')
fig.tight_layout()
save(fig, 'FigureS2_nylons')
print('figures written')
