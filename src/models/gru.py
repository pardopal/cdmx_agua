"""
models/gru.py — GRU de una capa con parámetros compartidos entre las 16 alcaldías.

Arquitectura:
  h_T   = GRU(x_{τ−52} … x_{τ−1})                     hidden_size = 16, 1 capa
  z     = [h_T ; one-hot alcaldía (16) ; vuln_z ; sen/cos semana objetivo (4)]
  η     = W·z + b                                     (cabeza lineal)
  log μ = log(POBTOT) + η                             (offset, igual que en los GLM)
  μ     = exp(log μ)                                  (activación positiva de salida)

Pérdida: PoissonNLLLoss(log_input=True) evaluada sobre log μ. Es matemáticamente
idéntica a usar μ = exp(·) con log_input=False, pero numéricamente más estable.

Entrenamiento: Adam(lr=1e-3), batch 16, máx. 200 épocas, early stopping con
paciencia 20 sobre la pérdida de validación; se restauran los mejores pesos.
Evaluación: model.eval() + torch.no_grad().
"""
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import CFG
from metrics import mean_poisson_deviance, mae


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class PipasGRU(nn.Module):
    def __init__(self, n_seq_features: int, n_static: int, hidden_size: int = 16, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(n_seq_features, hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size + n_static, 1)

    def forward(self, x_seq, x_static, offset):
        """Devuelve log μ. Usar .predict_mean() para μ = exp(log μ)."""
        _, h = self.gru(x_seq)                     # h: [num_layers, B, H]
        z = torch.cat([h[-1], x_static], dim=1)
        return offset + self.head(z).squeeze(-1)

    def predict_mean(self, x_seq, x_static, offset):
        return torch.exp(self.forward(x_seq, x_static, offset))


def _tensors(d):
    return (torch.tensor(d["X_seq"]), torch.tensor(d["X_static"]),
            torch.tensor(d["offset"], dtype=torch.float32), torch.tensor(d["y"], dtype=torch.float32))


@torch.no_grad()
def predict(model, d, batch=2048) -> np.ndarray:
    model.eval()
    xs, xst, off, _ = _tensors(d)
    out = [model.predict_mean(xs[i:i + batch], xst[i:i + batch], off[i:i + batch])
           for i in range(0, len(xs), batch)]
    return torch.cat(out).numpy().astype(np.float64)


@torch.no_grad()
def eval_loss(model, d, loss_fn, batch=2048) -> float:
    model.eval()
    xs, xst, off, y = _tensors(d)
    tot = 0.0
    for i in range(0, len(xs), batch):
        tot += loss_fn(model(xs[i:i + batch], xst[i:i + batch], off[i:i + batch]),
                       y[i:i + batch]).item() * len(xs[i:i + batch])
    return tot / len(xs)


def train_gru(splits: dict, seed: int, mcfg=CFG.model, verbose=True):
    set_seed(seed)
    tr, va = splits["train"], splits["val"]
    model = PipasGRU(tr["X_seq"].shape[2], tr["X_static"].shape[1],
                     hidden_size=mcfg.hidden_size, num_layers=mcfg.num_layers)
    # Inicialización del sesgo de salida en la tasa per cápita marginal del ENTRENAMIENTO:
    #   b0 = log( Σ y / Σ POBTOT )
    # Sin esto, con el offset log(POBTOT) ≈ 13, la red arranca prediciendo μ ≈ e^13
    # y las primeras épocas se gastan solo en bajar la escala.
    with torch.no_grad():
        model.head.bias.fill_(float(np.log(tr["y"].sum() / np.exp(tr["offset"]).sum())))
    opt = torch.optim.Adam(model.parameters(), lr=mcfg.lr)
    loss_fn = nn.PoissonNLLLoss(log_input=True, full=False, reduction="mean")
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*_tensors(tr)), batch_size=mcfg.batch_size, shuffle=True, generator=g)

    best_val, best_state, best_epoch, wait = np.inf, None, 0, 0
    history = []
    for epoch in range(1, mcfg.max_epochs + 1):
        t0 = time.time()
        model.train()
        run = 0.0
        for xs, xst, off, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(xs, xst, off), y)
            loss.backward()
            opt.step()
            run += loss.item() * len(y)
        train_loss_running = run / len(loader.dataset)
        # --- instrumentación por época (modo evaluación, sin gradientes) ---
        train_loss = eval_loss(model, tr, loss_fn)
        val_loss = eval_loss(model, va, loss_fn)
        mu_tr, mu_va = predict(model, tr), predict(model, va)
        history.append({"seed": seed, "epoch": epoch,
                        "train_loss_running": train_loss_running, "train_loss": train_loss,
                        "val_loss": val_loss,
                        "train_deviance": mean_poisson_deviance(tr["y"], mu_tr),
                        "val_deviance": mean_poisson_deviance(va["y"], mu_va),
                        "train_mae": mae(tr["y"], mu_tr), "val_mae": mae(va["y"], mu_va),
                        "seconds": time.time() - t0})
        if val_loss < best_val - 1e-7:
            best_val, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if verbose and (epoch % 10 == 0 or epoch == 1):
            h = history[-1]
            print(f"    seed {seed} | época {epoch:3d} | train {h['train_loss']:.4f} | val {h['val_loss']:.4f}"
                  f" | val dev {h['val_deviance']:.3f} | val MAE {h['val_mae']:.2f} | sin mejora {wait}")
        if wait >= mcfg.patience:
            if verbose:
                print(f"    seed {seed}: early stopping en época {epoch}; mejor época = {best_epoch}")
            break
    model.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    hist["best_epoch"] = best_epoch
    hist["stopped_epoch"] = epoch
    return model, hist
