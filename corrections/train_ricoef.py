#!/usr/bin/env python3
"""Ri-coef: the Ri-conditioned design as the paper describes it, with the predicted Ri fed to the coefficient heads only.

Runs the original driver of the Ri-conditioned networks (task_weight_optimization_ri_conditioned_new.py) with two additions:
  1. --design ricoef swaps the head module: the regime head reads h_s instead of [h_s; Ri]. The Richardson head, the
     coefficient heads, the order in which the heads are created, the losses, the task weighting, the data, the split and
     the seeds are unchanged. --design universal keeps the original heads (Ri to every head).
  2. epoch_log.csv records each task's weight (uncertainty 0.5*exp(-s_k), DWA w_k, manual 1) and mean training and
     validation loss; the weights of the last epoch are saved beside those of the lowest validation loss (best_model_*.pt).

Example: python train_ricoef.py --config config.yaml --architecture MLP --methods Uncertainty --seeds 42 123 456 --output_dir runs/ricoef
"""
import argparse, csv, sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archived_names  # noqa: F401, before the drivers
import multitask_neural_network_v2 as M
import task_weight_optimization_ri_conditioned_new as D

TASKS = ['viscosity', 'diffusivity', 'richardson', 'regime', 'positivity']


def _head(i, o):
    return nn.Sequential(nn.Linear(i, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, o))


class RiCoefHeads(nn.Module):
    """RichardsonConditionedHeads with one change: the regime head reads h_s alone. Same creation order as the original."""

    def __init__(self, feature_dim: int):
        super().__init__()
        self.richardson_head = _head(feature_dim, 1)
        self.regime_head = _head(feature_dim, 3)          # original: feature_dim + 1
        self.visc_head = _head(feature_dim + 1, 1)
        self.diff_head = _head(feature_dim + 1, 1)

    def forward(self, backbone_features):
        ri_pred = self.richardson_head(backbone_features)
        conditioned = torch.cat([backbone_features, ri_pred], dim=1)
        return (self.visc_head(conditioned), self.diff_head(conditioned), ri_pred,
                self.regime_head(backbone_features))     # original: self.regime_head(conditioned)


class Logged(D.TaskWeightExperimentRiConditioned):
    """The original experiment class plus the per-epoch log; no change to what is computed or to the random stream."""

    def run_experiment(self, method, train_loader, val_loader, test_loader, seed=42):
        self._run, self._val, self._ep = (method, seed), val_loader, 0
        self._sum, self._n = {'train': 0, 'eval': 0}, {'train': 0, 'eval': 0}
        r = super().run_experiment(method, train_loader, val_loader, test_loader, seed)
        torch.save({'model_state_dict': r['model'].state_dict(), 'final_weights': r['final_weights'],
                    'design': DESIGN, 'method': method, 'seed': seed, 'epochs': self._ep},
                   self.output_dir / f"final_model_{method}_Ri{self.architecture}_seed{seed}.pt")
        return r

    def _compute_task_losses(self, predictions, targets):
        losses = super()._compute_task_losses(predictions, targets)
        k = 'train' if torch.is_grad_enabled() else 'eval'
        self._sum[k] = self._sum[k] + torch.stack([losses[t].detach() for t in TASKS])
        self._n[k] += 1
        return losses

    def _mean(self, k):
        m = (self._sum[k] / self._n[k]).tolist() if self._n[k] else [float('nan')] * len(TASKS)
        self._sum[k], self._n[k] = 0, 0
        return m

    def _log(self, loader, weights, total):
        phase = 'val' if loader is self._val else 'test'
        if phase == 'val':
            self._ep += 1
        tr, ev = (self._mean('train') if phase == 'val' else [float('nan')] * len(TASKS)), self._mean('eval')
        f = self.output_dir / 'epoch_log.csv'
        new = not f.exists()
        with open(f, 'a', newline='') as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(['design', 'method', 'seed', 'epoch', 'phase', 'total']
                           + [f'w_{t}' for t in TASKS] + [f'train_{t}' for t in TASKS] + [f'{"eval"}_{t}' for t in TASKS])
            w.writerow([DESIGN, *self._run, self._ep, phase, total] + [weights[t] for t in TASKS] + tr + ev)

    def evaluate(self, model, loader, weights):
        self._sum['eval'], self._n['eval'] = 0, 0
        out = super().evaluate(model, loader, weights)
        self._log(loader, weights, out[0])
        return out

    def evaluate_uncertainty(self, model, loader, weighter):
        self._sum['eval'], self._n['eval'] = 0, 0
        out = super().evaluate_uncertainty(model, loader, weighter)
        self._log(loader, dict(zip(TASKS, (0.5 * torch.exp(-weighter.log_vars.detach())).tolist())), out[0])
        return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--architecture', choices=['MLP', 'ResMLP', 'TabTransformer'], required=True)
    p.add_argument('--methods', nargs='+', required=True, choices=['Manual', 'Uncertainty', 'DWA'])
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--design', choices=['ricoef', 'universal'], default='ricoef')
    p.add_argument('--epochs', type=int, default=None, help='override the number of epochs (for tests)')
    a = p.parse_args()
    DESIGN = a.design
    if DESIGN == 'ricoef':
        M.RichardsonConditionedHeads = RiCoefHeads
    c = yaml.safe_load(open(a.config))
    t = c['training']
    cfg = {'epochs': a.epochs or t.get('epochs', 300), 'learning_rate': t.get('learning_rate', 1e-3),
           'weight_decay': t.get('weight_decay', 1e-5), 'weight_learning_rate': t.get('weight_learning_rate', 0.025),
           'batch_size': t.get('batch_size', 8192), 'early_stopping_patience': t.get('early_stopping_patience', 20),
           'gradnorm_alpha': t.get('gradnorm_alpha', 1.5), 'dwa_temperature': t.get('dwa_temperature', 2.0)}
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'design.txt').write_text(f"{DESIGN}\n")
    exp = Logged(a.architecture, cfg, out, resume=False)
    exp.run_all_experiments(Path(c['paths']['data_dir']), Path(c['paths']['scaler_dir']), a.methods, a.seeds)
