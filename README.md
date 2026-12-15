# polymer-ffv-explainer

Code and data for *Testing Fragment-Masking Explanations of Polymer Free Volume Predictions*
(Abdulmujeeb T. Onawole and Kazeem O. Sulaiman).

A relational graph convolutional network (RGCN) predicts fractional free volume (FFV) from a polymer
repeat unit. Its fragment-masking explanations are then tested on a held-out nylon series, on exact CF3
matched pairs and against random masks of the same size.

## The data split

`data/ffv_split.csv` lists every polymer used (7,874) with its SMILES, FFV value and partition:

| Partition | Polymers | Used for |
|---|---|---|
| `train` | 5,242 | fitting the models |
| `select` | 746 | choosing the five ensemble members |
| `calib` | 746 | setting the dispersion cutoffs |
| `test` | 1,140 | the reported results |

Polymers that share a scaffold are always in the same partition. `prepare_split.py` recreates this file.
Its SHA-256 is `44069d6c9a7f3e53f0483af92d0cb0d9a59b20697c70407dc259be8efaae5663`, so you can check that a rebuilt file is identical.

## Contents

| File or folder | Content |
|---|---|
| `data/ffv_data.csv` | the cleaned data: the 7,892 polymers with an FFV value |
| `data/ffv_split.csv` | the split (with `split_manifest.json`) |
| `results/` | predictions, hyperparameters, ensemble members, scenarios, attributions, matched pairs, baselines |
| `prepare_split.py` | builds the split |
| `ffv_lib.py`, `pipeline.py` | graphs, model, training, ensemble and explanation tests |
| `run_training.py` | runs the full pipeline (a GPU is recommended) |
| `motif_random_control.py` | motif masks against random masks, and single-atom nylon masking |
| `intervals.py` | bootstrap intervals for the scenario and CF3 comparisons |
| `make_tables.py`, `make_figures.py` | Supporting Information tables and the result figures |

## Use

Install the packages in `requirements.txt`. The tables, figures and intervals come straight from the
stored results:

```
python make_tables.py
python make_figures.py
python intervals.py
```

To retrain from the start (about 3 hours on one NVIDIA T4):

```
python prepare_split.py
python run_training.py
python motif_random_control.py
```

Model weights are written to `ffv_out/` by the training run.

## Data source

`data/ffv_data.csv` holds the FFV values taken from the multi-property table of the [NeurIPS Open Polymer Prediction 2025](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025)
competition, which describes it as an open-source dataset. Please cite it when reusing the data:

> Gang Liu, Jiaxin Xu, Eric Inae, Yihan Zhu, Ying Li, Tengfei Luo, Meng Jiang, Yao Yan, Walter Reade,
> Sohier Dane, Addison Howard and María Cruz. NeurIPS - Open Polymer Prediction 2025.
> https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025, 2025. Kaggle.

## Contact

Abdulmujeeb T. Onawole, atonawole@gmail.com
