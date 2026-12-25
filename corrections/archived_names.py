"""Makes the network modules of this package importable under the file names of the original training scripts.

The drivers in this folder import `train_new_coeff`, `multitask_neural_network_v2` and so on. `src/ml_sgs` holds the same
files under other names. Import this module before the drivers.
"""
import importlib
import sys

NAMES = {
    "train_new_coeff": "ml_sgs.training.train_baseline",
    "train_resmlp": "ml_sgs.training.train_resmlp",
    "train_tab_transformer": "ml_sgs.training.train_tab_transformer",
    "multitask_neural_network_v2": "ml_sgs.models.ri_conditioned",
    "train_q2_models": "ml_sgs.training.train_q2_models",
    "train_q3_models": "ml_sgs.training.train_q3_models",
}

for old, new in NAMES.items():
    if old not in sys.modules:
        sys.modules[old] = importlib.import_module(new)
