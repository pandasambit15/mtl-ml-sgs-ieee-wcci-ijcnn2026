#!/usr/bin/env python3
"""Q3-staged: the Q3 cascade trained in its three stages, with uncertainty weighting and a backbone that learns throughout.

Stage 1 trains the backbone and the Richardson head; stage 2 freezes the Richardson head and trains the backbone and the
regime head; stage 3 freezes both and trains the backbone and the coefficient heads on all losses. The model, losses, data
and split are those of the original driver (task_weight_optimization_q2_q3.py). There is no early stopping, and every stage
hands its last weights on. The learning rate is halved after 10 epochs without a lower validation loss, as for Q2. The
weights at the end of each stage, those of the lowest stage-3 validation loss (recipe) and those of the last epoch are saved.
--select coef judges stage 3 on the coefficient and positivity terms of the loss; the scores in results/ use it.

Example: python train_q3_staged.py --config config.yaml --seed 42 --select coef --out runs/q3_staged_42
"""
import argparse, csv, time
from pathlib import Path
import numpy as np
import torch
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, Dataset
import archived_names  # noqa: F401, before the drivers
from experiment_utils import load_experiment_data, compute_regression_metrics
from task_weight_optimization_q2_q3 import TaskWeightExperimentQ2Q3, UncertaintyWeighting, predictions_dict_from_model_output

TASKS = ("viscosity", "diffusivity", "richardson", "regime", "positivity")
COEF = ("viscosity", "diffusivity", "positivity")


class Batched(Dataset):
    """The recipe's dataset read a batch at a time: same values, same order, no per-sample Python calls."""
    def __init__(self, d): self.i, self.b = np.asarray(d.indices), d.base_dataset
    def __len__(self): return len(self.i)
    def __getitems__(self, idx):
        j, b, f = self.i[idx], self.b, lambda a: torch.from_numpy(a).float()
        return f(b.features[j]), dict(viscosity=f(b.visc_coeff[j, 0]), diffusivity=f(b.diff_coeff[j, 0]), richardson=f(b.ri_smag[j, 0]), regime=torch.from_numpy(b.regime[j]).long())


def loaders(cfg):
    tr, va, _ = load_experiment_data(Path(cfg["paths"]["data_dir"]), Path(cfg["paths"]["scaler_dir"]))
    return [DataLoader(Batched(d), batch_size=cfg["training"]["batch_size"], shuffle=s, collate_fn=lambda x: x) for d, s in ((tr, True), (va, False))]


class Order:
    """Gives the loaders their own copy of the random stream. On a GPU dropout does not draw from the CPU stream that sets the batch order; on a
    CPU it does. With this the batch order of every epoch is the one that the original GPU runs drew for the same seed."""
    def __init__(self): self.state = torch.get_rng_state()
    def __call__(self, loader):
        other = torch.get_rng_state(); torch.set_rng_state(self.state)
        it = iter(loader); first = next(it)
        self.state = torch.get_rng_state(); torch.set_rng_state(other)
        yield first
        yield from it


class Staged(TaskWeightExperimentQ2Q3):
    def move(self, batch): return batch[0].to(self.device), {k: v.to(self.device) for k, v in batch[1].items()}

    @torch.no_grad()
    def evaluate_stage(self, model, batches, weighter, stage):
        """Terms 0.5 (w L + s) of the full loss, plain losses (mean over batches, as evaluate_uncertainty) and skill."""
        tasks = self.stage_task_names[stage]; model.eval(); loss, n = torch.zeros(len(tasks), device=self.device), 0
        P, T = {k: [] for k in tasks if k != "positivity"}, {k: [] for k in tasks if k != "positivity"}
        for features, targets in map(self.move, batches):
            predictions = predictions_dict_from_model_output(model(features), "Q3", stage)
            losses = self._compute_task_losses(predictions, targets, stage)
            loss += torch.stack([losses[k] for k in tasks]); n += 1
            for k in P: P[k].append((predictions[k].argmax(1) if k == "regime" else predictions[k]).cpu()); T[k].append(targets[k].cpu())
        loss /= n; s = weighter.log_vars.detach()
        skill = {k: float((torch.cat(P[k]) == torch.cat(T[k])).float().mean()) if k == "regime" else
                 float(compute_regression_metrics(torch.cat(P[k]).numpy(), torch.cat(T[k]).numpy())["r2"]) for k in P}
        return dict(zip(tasks, (0.5 * torch.exp(-s) * loss + 0.5 * s).tolist())), dict(zip(tasks, loss.tolist())), skill

    def train_q3_staged(self, train_loader, val_loader, seed, select="full"):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = self._create_model().to(self.device)
        order = Order()
        save = lambda name, sd, **kw: torch.save(dict(model_state_dict=sd, config=self.config, architecture=f"Q3-{self.architecture}", method="Uncertainty",
                                                      seed=seed, select=select, curriculum="Q3-staged", **kw), self.output_dir / f"{name}_Q3staged_{self.architecture}_seed{seed}.pt")
        copy = lambda: {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
        log = csv.writer(open(self.output_dir / "epochs.csv", "w", newline="", buffering=1))
        log.writerow(["stage", "epoch", "learning_rate", *(f"log_var_{k}" for k in TASKS), *(f"train_{k}" for k in TASKS), *(f"val_{k}" for k in TASKS),
                      "val_full_loss", "val_coef_terms", "val_K_m_r2", "val_K_h_r2", "val_Ri_r2", "val_regime_accuracy", "seconds"])
        best, best_state, best_epoch = float("inf"), None, None
        for stage in [1, 2, 3]:
            tasks = self.stage_task_names[stage]
            model.set_stage(stage)
            trainable = [p for p in model.parameters() if p.requires_grad]
            optimizer = optim.AdamW(trainable, lr=self.config['learning_rate'],
                                    weight_decay=self.config.get('weight_decay', 1e-5))
            weighter = UncertaintyWeighting(n_tasks=len(tasks)).to(self.device)
            weight_optimizer = optim.Adam([weighter.log_vars], lr=self.config.get('weight_learning_rate', 0.025))
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
            for epoch in range(1, self.stage_epochs[stage] + 1):
                t0, lr = time.time(), optimizer.param_groups[0]["lr"]
                model.train(); train = torch.zeros(len(tasks), device=self.device)
                for features, targets in map(self.move, order(train_loader)):
                    predictions = predictions_dict_from_model_output(model(features), "Q3", stage)
                    losses = self._compute_task_losses(predictions, targets, stage)
                    loss_tensor = torch.stack([losses[k] for k in tasks]); train += loss_tensor.detach()
                    total = torch.sum(0.5 * torch.exp(-weighter.log_vars) * loss_tensor + 0.5 * weighter.log_vars)
                    optimizer.zero_grad()
                    weight_optimizer.zero_grad()
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    weight_optimizer.step()
                terms, val, skill = self.evaluate_stage(model, order(val_loader), weighter, stage)
                full, coef = sum(terms.values()), sum(terms[k] for k in COEF) if stage == 3 else ""
                score = coef if stage == 3 and select == "coef" else full
                scheduler.step(score)
                s, tr = dict(zip(tasks, weighter.log_vars.tolist())), dict(zip(tasks, (train / len(train_loader)).tolist()))
                log.writerow([stage, epoch, lr, *(d.get(k, "") for d in (s, tr, val) for k in TASKS), full, coef,
                              *(skill.get(k, "") for k in TASKS[:4]), round(time.time() - t0, 1)])
                if stage == 3 and score < best: best, best_epoch, best_state = score, epoch, copy()
            if stage < 3: save(f"stage{stage}_end", copy())
        save("recipe", best_state, stage3_epoch=best_epoch); save("final", copy(), stage3_epoch=self.stage_epochs[3])
        print("recipe checkpoint: stage-3 epoch", best_epoch, "score", best, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--config", required=True); a.add_argument("--seed", type=int, required=True); a.add_argument("--out", required=True)
    a.add_argument("--epochs", type=int, nargs=3); a.add_argument("--select", choices=("full", "coef"), default="full"); a.add_argument("--architecture", choices=("MLP", "ResMLP", "TabTransformer"), default="MLP"); a = a.parse_args()
    cfg = yaml.safe_load(open(a.config)); c = dict(cfg["training"])
    if a.epochs: c.update(zip(("stage1_epochs", "stage2_epochs", "stage3_epochs"), a.epochs))
    x = Staged(a.architecture, "Q3", c, Path(a.out)); print(a.architecture, "on", x.device, "epochs", x.stage_epochs, "select", a.select, "seed", a.seed, "torch", torch.__version__, flush=True)
    x.train_q3_staged(*loaders(cfg), a.seed, a.select)
