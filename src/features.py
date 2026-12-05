"""
features.py — Ventanas de 52 semanas → objetivo t+1, escalamiento sin fuga y división cronológica.

Para cada alcaldía a y semana objetivo τ (con τ ≥ 52):
  y            = pipas[a, τ]                          (conteo, sin transformar)
  offset       = log(POBTOT_a)                        (mismo offset en todos los modelos)
  X_seq (GRU)  = 52 pasos τ−52 … τ−1, cada uno con
                 [z(log1p pipas), z(log1p faltas), z(log1p fugas), sen/cos semana (2 armónicos)]
  X_static GRU = [one-hot alcaldía (16), z(vulnerabilidad), sen/cos semana objetivo (4)]
  X_glm        = [rezagos 1,2,4,52 de z(log1p pipas),
                  rezagos 1,2 de z(log1p faltas) y z(log1p fugas),   ← operativas
                  sen/cos semana objetivo (4),                       ← temporales
                  z(vulnerabilidad)]                                 ← territoriales
                 + constante (se añade en el modelo)

Escalamiento: media y desviación de log1p(conteo) se ajustan SOLO con semanas
del periodo de entrenamiento (año de inicio ≤ 2022). Validación y prueba
reutilizan esos parámetros.

División por año de la semana OBJETIVO: train 2019–2022, val 2023, test 2024–2025.
Las ventanas de val/test pueden incluir semanas de años anteriores: son
observaciones pasadas disponibles al momento de pronosticar, no fuga de información.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import CFG

COUNT_VARS = ["pipas", "faltas", "fugas"]


def harmonics(weeks: pd.Series | pd.DatetimeIndex, k: int = CFG.model.n_harmonics) -> np.ndarray:
    """Codificación cíclica de la semana del año (semana 52 queda junto a la semana 1)."""
    w = pd.DatetimeIndex(weeks).isocalendar().week.values.astype(float)
    cols = []
    for h in range(1, k + 1):
        cols += [np.sin(2 * np.pi * h * w / 52.18), np.cos(2 * np.pi * h * w / 52.18)]
    return np.column_stack(cols)


@dataclass
class Scaler:
    mean: dict
    std: dict

    @classmethod
    def fit(cls, panel: pd.DataFrame, last_year: int):
        tr = panel[panel["semana"].dt.year <= last_year]
        mean = {v: float(np.log1p(tr[v]).mean()) for v in COUNT_VARS}
        std = {v: float(np.log1p(tr[v]).std(ddof=0)) for v in COUNT_VARS}
        return cls(mean, std)

    def transform(self, x: np.ndarray, var: str) -> np.ndarray:
        return (np.log1p(x) - self.mean[var]) / self.std[var]


def build_samples(panel: pd.DataFrame, cfg=CFG):
    W = cfg.time.window
    scaler = Scaler.fit(panel, cfg.time.scaler_last_year)
    alcs = panel.drop_duplicates("alc_idx").sort_values("alc_idx")
    n_a = len(alcs)
    weeks = pd.DatetimeIndex(sorted(panel["semana"].unique()))
    n_t = len(weeks)
    # Matrices [tiempo, alcaldía]
    mats = {v: panel.pivot(index="semana", columns="alc_idx", values=v).loc[weeks].values
            for v in COUNT_VARS}
    zmats = {v: scaler.transform(mats[v], v) for v in COUNT_VARS}
    harm = harmonics(weeks)                                   # [n_t, 4]
    onehot = np.eye(n_a)

    seq, stat, glm, off, y, meta = [], [], [], [], [], []
    pl, ol = cfg.model.poisson_pipas_lags, cfg.model.poisson_operativas_lags
    for a in range(n_a):
        row = alcs.iloc[a]
        for tau in range(W, n_t):
            win = slice(tau - W, tau)
            seq.append(np.column_stack([zmats["pipas"][win, a], zmats["faltas"][win, a],
                                        zmats["fugas"][win, a], harm[win]]))
            stat.append(np.concatenate([onehot[a], [row["vuln_z"]], harm[tau]]))
            glm.append(np.concatenate([[zmats["pipas"][tau - k, a] for k in pl],
                                       [zmats["faltas"][tau - k, a] for k in ol],
                                       [zmats["fugas"][tau - k, a] for k in ol],
                                       harm[tau], [row["vuln_z"]]]))
            off.append(row["log_pob"])
            y.append(mats["pipas"][tau, a])
            meta.append((row["folio_mun"], row["alcaldia"], row["tercil_vuln"], a, weeks[tau],
                         mats["pipas"][tau - 1, a], mats["pipas"][tau - 52, a]))
    meta = pd.DataFrame(meta, columns=["folio_mun", "alcaldia", "tercil_vuln", "alc_idx",
                                       "semana", "y_lag1", "y_lag52"])
    meta["anio"] = meta["semana"].dt.year
    glm_names = ([f"pipas_lag{k}" for k in pl] + [f"faltas_lag{k}" for k in ol]
                 + [f"fugas_lag{k}" for k in ol]
                 + [f"{f}{h}" for h in range(1, cfg.model.n_harmonics + 1) for f in ("sin", "cos")]
                 + ["vuln_z"])
    data = {"X_seq": np.asarray(seq, dtype=np.float32), "X_static": np.asarray(stat, dtype=np.float32),
            "X_glm": np.asarray(glm, dtype=np.float64), "offset": np.asarray(off, dtype=np.float64),
            "y": np.asarray(y, dtype=np.float64), "meta": meta, "glm_names": glm_names,
            "scaler": scaler}
    return data


def split(data: dict, cfg=CFG) -> dict:
    yrs = data["meta"]["anio"].values
    masks = {"train": np.isin(yrs, cfg.time.train_years),
             "val": np.isin(yrs, cfg.time.val_years),
             "test": np.isin(yrs, cfg.time.test_years)}
    out = {}
    for k, m in masks.items():
        out[k] = {key: (val[m] if isinstance(val, np.ndarray) else val.loc[m].reset_index(drop=True))
                  for key, val in data.items() if key in ("X_seq", "X_static", "X_glm", "offset", "y", "meta")}
    return out


def split_summary(splits: dict) -> pd.DataFrame:
    rows = []
    for k, d in splits.items():
        m = d["meta"]
        rows.append({"conjunto": k, "n_obs": len(m), "semanas": m["semana"].nunique(),
                     "desde": m["semana"].min().date(), "hasta": m["semana"].max().date(),
                     "media_y": round(float(d["y"].mean()), 2), "var_y": round(float(d["y"].var()), 2)})
    return pd.DataFrame(rows)
