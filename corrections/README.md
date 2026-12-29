# Ri-coef and the staged Q3

This folder holds the two designs of the IJCNN 2026 paper that had not been trained as the paper describes them. See
[CORRECTIONS.md](../CORRECTIONS.md) for the background.

| Name here | Design in the paper | What it is | Trained for |
|---|---|---|---|
| Ri-coef | Ri-Cond | Predicted Ri fed to the viscosity and diffusivity heads only | MLP, ResMLP and TabTransformer; uncertainty, manual and DWA weighting |
| Q3-staged | Q3 | Layers of Q2, trained in three stages with a backbone that learns throughout | MLP, ResMLP and TabTransformer; uncertainty weighting |

Every combination has three trainings (seeds 42, 123 and 456), with the data, split and settings of the paper's networks. The networks
that the paper calls Q1 already feed Ri to every head, as the paper says, so they are unchanged.

## Results

Viscosity R² of the MLP with uncertainty weighting, seeds 42 / 123 / 456, weights of the lowest validation loss:

| Design | ARM, active turbulence | ARM, full domain | RCE, full domain |
|---|---|---|---|
| Baseline | -0.040 / 0.167 / 0.150 | 0.250 / 0.540 / 0.531 | 0.713 / 0.801 / 0.794 |
| Ri-Cond (Ri to every head) | 0.432 / 0.432 / 0.286 | 0.670 / 0.669 / 0.459 | 0.773 / 0.770 / 0.725 |
| Q1 (the same design, trained again) | -0.610 / 0.063 / -0.354 | 0.119 / 0.476 / 0.193 | 0.722 / 0.747 / 0.681 |
| **Ri-coef** | 0.513 / 0.462 / 0.293 | 0.721 / 0.688 / 0.598 | 0.772 / 0.761 / 0.771 |
| Q2 | 0.513 / 0.044 / 0.504 | 0.716 / 0.485 / 0.709 | 0.766 / 0.772 / 0.772 |
| Q3, as trained for the paper | -0.381 / -1.586 / 0.308 | 0.276 / -0.311 / 0.616 | 0.809 / 0.808 / 0.811 |
| **Q3-staged** | -0.399 / -1.623 / -0.213 | 0.201 / -0.396 / 0.273 | 0.742 / 0.740 / 0.738 |
| Q4 | 0.368 / 0.479 / 0.392 | 0.566 / 0.690 / 0.642 | 0.772 / 0.783 / 0.784 |

Test-split R² of Ri-coef in the form of Table II of the paper (last epoch, mean ± standard deviation over three seeds):

| Backbone | Weighting | Viscosity | Diffusivity | Ri |
|---|---|---|---|---|
| MLP | Manual | 0.636 ± 0.027 | 0.631 ± 0.028 | 0.698 ± 0.195 |
| MLP | Uncertainty | 0.830 ± 0.004 | 0.828 ± 0.005 | 0.843 ± 0.027 |
| MLP | DWA | 0.625 ± 0.017 | 0.625 ± 0.013 | 0.715 ± 0.020 |
| ResMLP | Manual | 0.710 ± 0.002 | 0.707 ± 0.002 | 0.934 ± 0.018 |
| ResMLP | Uncertainty | 0.869 ± 0.005 | 0.867 ± 0.005 | 0.895 ± 0.018 |
| ResMLP | DWA | 0.307 ± 0.020 | 0.304 ± 0.015 | 0.640 ± 0.031 |
| TabTransformer | Manual | 0.641 ± 0.040 | 0.635 ± 0.049 | 0.838 ± 0.251 |
| TabTransformer | Uncertainty | 0.822 ± 0.003 | 0.818 ± 0.004 | 0.981 ± 0.003 |
| TabTransformer | DWA | 0.270 ± 0.027 | 0.261 ± 0.025 | 0.805 ± 0.234 |

Q3-staged with uncertainty weighting, in the same form:

| Backbone | Viscosity | Diffusivity | Ri |
|---|---|---|---|
| MLP | 0.776 ± 0.005 | 0.774 ± 0.007 | 0.850 ± 0.098 |
| ResMLP | 0.769 ± 0.009 | 0.766 ± 0.010 | 0.974 ± 0.001 |
| TabTransformer | 0.775 ± 0.004 | 0.776 ± 0.008 | 0.508 ± 0.023 |

The full-domain scores of Q3-staged with the ResMLP and the TabTransformer, beside those of Q2 and of the paper's Q3, are in Section 2 of
[CORRECTIONS.md](../CORRECTIONS.md).

`results/full_domain_scores.csv` and `results/test_split_scores.csv` hold every network of these tables, for both coefficients, all and active points, and both
sets of weights (lowest validation loss and last epoch). Active points are those with a coefficient above 10⁻¹⁰ m² s⁻¹.

## Training

```bash
pip install -e .            # from the root of the repository
cd corrections
# set the two paths in config.yaml to the extracted training data of the Zenodo archive
python train_ricoef.py --config config.yaml --architecture MLP --methods Uncertainty --seeds 42 123 456 --output_dir runs/ricoef
python train_q3_staged.py --config config.yaml --seed 42 --select coef --out runs/q3_staged_42
```

Both scripts take `--architecture` with `MLP`, `ResMLP` or `TabTransformer`; `train_q3_staged.py` uses `MLP` unless told otherwise.

## Files

| File | Content |
|---|---|
| `train_ricoef.py`, `train_q3_staged.py` | The two corrected trainings |
| `task_weight_optimization_*.py`, `experiment_utils.py` | Original drivers and data loading, which the two scripts use. Two changes, neither of which affects training: the `verbose` argument of the scheduler, which recent PyTorch versions no longer accept, is left out, and the plot of the task weights also works for a single weighting |
| `archived_names.py` | Lets the drivers find the network modules in `src/ml_sgs` under their original file names |
| `config.yaml` | Settings used for the networks |
